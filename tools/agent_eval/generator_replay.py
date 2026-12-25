"""Replay a frozen question + context against Flash. No retrieval or grading.

Run using python -m tools.agent_eval.generator_replay. All variants of one
experiment share one SQLite ledger. Reservations survive interrupted calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

MODEL = "deepseek-flash"
MAX_OUTPUT = 3000
# Conservative peak, cache miss, in tenths of a microdollar per token.
INPUT_RATE = 3
OUTPUT_RATE = 12
UNITS = 10_000_000


def dump(path: Path, data: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(data, out, ensure_ascii=False, indent=2)


def request_body(item: dict[str, Any], max_output: int = MAX_OUTPUT) -> dict[str, Any]:
    """Only these two messages go to the provider, never the saved answer."""
    if set(item) != {"id", "system", "user"}:
        raise ValueError("Unexpected replay fields")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", item["id"]):
        raise ValueError("Invalid case id")
    messages = []
    for role in ("system", "user"):
        value = item[role]
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Missing message")
        messages.append({"role": role, "content": value})
    if type(max_output) is not int or max_output < 1:
        raise ValueError("Invalid output budget")
    return dict(model=MODEL, messages=messages, temperature=0,
                max_tokens=max_output, thinking={"type": "disabled"})


class Budget:
    """Atomic reservations in integer units, shared across processes."""

    def __init__(self, path: Path, dollars: int) -> None:
        self.path = path
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS limits("
                       "id INTEGER PRIMARY KEY, amount INTEGER)")
            db.execute("INSERT OR IGNORE INTO limits VALUES(1, ?)",
                       (dollars * UNITS,))
            if db.execute("SELECT amount FROM limits").fetchone()[0] != dollars * UNITS:
                raise ValueError("Changed budget for existing experiment")
            db.execute("CREATE TABLE IF NOT EXISTS calls("
                       "id TEXT PRIMARY KEY, reserved INTEGER, spent INTEGER)")

    def reserve(self, key: str, size: int, max_output: int = MAX_OUTPUT) -> None:
        if type(max_output) is not int or max_output < 1:
            raise ValueError("Invalid output budget")
        amount = (size + 2048) * INPUT_RATE + max_output * OUTPUT_RATE
        with sqlite3.connect(self.path, timeout=30) as db:
            db.execute("BEGIN IMMEDIATE")
            cap = db.execute("SELECT amount FROM limits").fetchone()[0]
            used = db.execute(
                "SELECT coalesce(sum(reserved+spent),0) FROM calls"
            ).fetchone()[0]
            if used + amount > cap:
                raise ValueError("Shared budget exhausted")
            db.execute("INSERT INTO calls VALUES(?,?,0)", (key, amount))

    def settle(self, key: str, usage: dict[str, int]) -> None:
        cost = (usage["prompt_tokens"] * INPUT_RATE
                + usage["completion_tokens"] * OUTPUT_RATE)
        with sqlite3.connect(self.path, timeout=30) as db:
            db.execute("UPDATE calls SET reserved=0, spent=? WHERE id=?",
                       (cost, key))

    def totals(self) -> dict[str, float]:
        with sqlite3.connect(self.path) as db:
            pending, spent = db.execute(
                "SELECT sum(reserved),sum(spent) FROM calls"
            ).fetchone()
            return {"pending_usd": (pending or 0) / UNITS,
                    "spent_upper_usd": (spent or 0) / UNITS}


def run_call(item: dict[str, Any], folder: Path, budget: Budget,
             client: httpx.Client, *, max_output: int = MAX_OUTPUT,
             archive_response: bool = False) -> None:
    request = request_body(item, max_output)
    payload = json.dumps(request, ensure_ascii=False).encode("utf-8")
    target = folder / item["id"]
    key = f"{folder.name}/{target.name}"
    if target.exists():
        raise FileExistsError(target)
    budget.reserve(key, len(payload), max_output)
    target.mkdir()
    (target / "request.json").write_bytes(payload)
    started = time.monotonic()
    record: dict[str, Any] = {
        "request_sha256": hashlib.sha256(payload).hexdigest(),
        "started": time.time(), "status": "error",
    }
    try:
        response = client.post("https://api.deepseek.com/chat/completions",
                               content=payload)
        record["http"] = response.status_code
        if not response.is_success:
            # Error bodies may echo credentials. Only retain the HTTP code.
            return
        if archive_response:
            (target / "response.json").write_bytes(response.content)
        data = response.json()
        choice = data["choices"][0]
        raw = choice["message"]["content"]
        if not isinstance(raw, str):
            raise ValueError("No textual content")
        (target / "raw.txt").write_text(raw, encoding="utf-8", newline="")
        record.update(model=data["model"], response_id=data.get("id"),
                      finish_reason=choice["finish_reason"], usage=data["usage"])
        if data["model"] != MODEL:
            raise ValueError("Unexpected model")
        budget.settle(key, data["usage"])
        record["status"] = "received"
    except Exception as exc:
        record["failure"] = type(exc).__name__
    finally:
        record["seconds"] = round(time.monotonic() - started, 3)
        dump(target / "call.json", record)
        print(key, record["status"], record.get("http"),
              record.get("failure", ""), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("variant")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--case", action="append")
    parser.add_argument("--budget", type=int, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.variant):
        parser.error("Invalid variant")
    root = args.run.resolve()
    if not root.is_relative_to(Path("test_data").resolve()):
        parser.error("Expected experiment in test_data")
    load_dotenv(".env")
    budget = Budget(root / "ledger.sqlite", args.budget)
    folder = root / "calls" / args.variant
    folder.mkdir(exist_ok=True, parents=True)
    with (root / "inputs" / f"{args.variant}.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    todo = []
    for item in rows:
        if args.case and item["id"] not in args.case:
            continue
        request = request_body(item)
        target = folder / item["id"]
        if target.exists():
            if json.loads((target / "request.json").read_text(
                    encoding="utf-8")) != request:
                raise ValueError("Changed input for existing attempt")
            continue
        todo.append(item)
    headers = {"Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"],
               "Content-Type": "application/json"}
    with httpx.Client(timeout=130, headers=headers) as client:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(run_call, item, folder, budget, client)
                    for item in todo]
            for job in jobs:
                job.result()
    print(budget.totals())


if __name__ == "__main__":
    main()
