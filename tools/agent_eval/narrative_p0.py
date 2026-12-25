"""Reproduce the narrative pilot on an immutable Scene20 input.

The default mode only prepares inputs. No evaluation data is imported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import httpx
from dotenv import dotenv_values

from src.agent.prompts.final_answer_prompt import answer_parser
from src.agent.services.narrative_context import (
    graph_hints, ordered_readings, supplement,
)
from src.agent.services.narrative_events import (
    event_prompt, link_prompt, parse_events, parse_links, render_events, render_links,
)
from tools.agent_eval.generator_replay import (
    MAX_OUTPUT, Budget, dump, request_body, run_call,
)

Row = dict[str, Any]
ROOT = Path("test_data/generator_mvp")
HISTORY = ROOT / "search_experiments/run03"
SNAP = Path("processed_data/final_snapshot_fullbook_verify_20260502")
ARMS = ("A", "B", "H1", "C", "C_text", "D", "Revision")


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def freeze(path: Path, data: Any) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if read(path) != json.loads(json.dumps(data, ensure_ascii=False)):
            raise ValueError(f"Experiment input has changed: {path}")
    else:
        dump(path, data)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_rows(name: str) -> list[Row]:
    with (SNAP / f"{name}.jsonl").open(encoding="utf-8-sig") as src:
        return [json.loads(line) for line in src]


def prepare(run: Path, cases: list[str]) -> None:
    texts = {x["chapter_id"]: x["text"] for x in load_rows("chapters")}
    sums = {x["chapter_id"]: x["summary"] for x in load_rows("chapter_summaries")}
    entities, relations = load_rows("entities_merged"), load_rows("relations")
    for q in cases:
        msg = read(HISTORY / f"messages/Scene20/{q}.json")
        selection = read(HISTORY / f"selection/Scene20/{q}.json")
        old = read(HISTORY / f"shown/Scene20/{q}.json")
        old_call = HISTORY / "calls" / old["attempts"][-1] / q
        if (msg["id"] != q or sha(msg["user"]) != selection["hash"]
                or request_body(msg) != read(old_call / "request.json")):
            raise ValueError("Frozen request mismatch")
        if parse_answer((old_call / "raw.txt").read_text(encoding="utf-8"))[
            "answer"
        ] != old["answer"]:
            raise ValueError("Frozen answer mismatch")
        blocks = selection["full"]
        if len(set(blocks)) != len(blocks):
            raise ValueError("Duplicate reading")
        book = {c: texts[c] for c in blocks}
        summaries = {c: sums[c] for c in blocks}
        user = msg["user"]
        question = user.split("\n\n", 1)[0].split("\n", 1)[1]
        hints = graph_hints(question, blocks, entities, relations)
        freeze(run / f"frozen/{q}.json", dict(
            id=q, question=question, blocks=blocks, original=old,
            snapshot=SNAP.name, message_hash=sha(user),
            sources=[dict(chapter_id=c, chunk_id=f"full_block_{c}",
                          text_sha256=sha(book[c]), summary_sha256=sha(sums[c]))
                     for c in blocks],
            book={str(c): t for c, t in book.items()},
            summaries={str(c): t for c, t in summaries.items()},
            hints={str(c): t for c, t in hints.items()},
        ))
        baseline = run / "inputs"
        freeze(baseline / f"A/{q}.json", msg)
        freeze(baseline / f"H1/{q}.json",
               dict(msg, user=ordered_readings(user, book)))
        extra = "\n\n".join(f"Блок {c}\n{s}" for c, s in summaries.items())
        freeze(baseline / f"B/{q}.json", dict(
            msg, user=supplement(user, "ПОЛНЫЕ СВОДКИ БЛОКОВ", extra)))
        for variant, data in (("events", hints), ("events_text", None)):
            item = event_prompt(question, book, summaries, data)
            freeze(baseline / f"{variant}/{q}.json", dict(id=q, **item))
        print("Prepared", q, len(blocks), len(user), flush=True)


def parse_answer(raw: str) -> Row:
    answer = answer_parser.invoke(raw)
    return dict(answer=answer.final_answer,
                status="ok" if answer.has_evidence else "no_evidence")


class Trial:
    def __init__(self, run: Path, client: httpx.Client, cap: int) -> None:
        self.run = run
        self.client = client
        self.budget = Budget(run / "ledger.sqlite", cap)

    def invoke(self, stage: str, message: Row, parser: Callable[[str], Row],
               tokens: int = MAX_OUTPUT) -> Row:
        q = message["id"]
        attempts = []
        for attempt in range(1, 3):
            output = tokens * attempt if tokens > MAX_OUTPUT else tokens
            payload = request_body(message, output)
            folder = self.run / "calls" / f"{stage}_{attempt}"
            folder.mkdir(exist_ok=True, parents=True)
            loc = folder / q
            attempts.append(folder.name)
            if not loc.exists():
                run_call(message, folder, self.budget, self.client,
                         max_output=output, archive_response=True)
            if payload != read(loc / "request.json"):
                raise ValueError(f"Changed request for {stage}/{q}")
            if not (loc / "call.json").exists():
                freeze(loc / "interrupted.json", {"status": "incomplete"})
                continue
            meta = read(loc / "call.json")
            if meta["status"] != "received":
                if meta.get("http") in (429, 502, 503, 504, None):
                    continue
                raise RuntimeError(f"{stage}/{q}: HTTP {meta.get('http')}")
            try:
                data = parser((loc / "raw.txt").read_text(encoding="utf-8"))
            except ValueError as exc:
                freeze(loc / "invalid.json", {"error": type(exc).__name__})
                continue
            return dict(data, id=q, attempts=attempts)
        raise RuntimeError(f"Failed attempts: {stage}/{q}")

    def extract(self, stage: str, q: str) -> None:
        case = read(self.run / f"frozen/{q}.json")
        book = {int(c): t for c, t in case["book"].items()}
        hints = None if stage == "events_text" else {
            int(c): t for c, t in case["hints"].items()
        }
        msg = read(self.run / f"inputs/{stage}/{q}.json")
        events = self.invoke(stage + "_v2", msg,
                             lambda s: parse_events(s, book, hints), 16384)
        freeze(self.run / f"parsed/{stage}/{q}.json", events)
        base = read(self.run / f"inputs/A/{q}.json")
        context = base["user"] + "\n\n" + render_events(events)
        variant = "C_text" if hints is None else "C"
        freeze(self.run / f"inputs/{variant}/{q}.json", dict(base, user=context))
        if hints is not None:
            prompt = dict(id=q, **link_prompt(case["question"], events))
            freeze(self.run / f"inputs/links/{q}.json", prompt)
            links = self.invoke("links_v2", prompt, lambda s: parse_links(s, events), 8192)
            freeze(self.run / f"parsed/links/{q}.json", links)
            freeze(self.run / f"inputs/D/{q}.json",
                   dict(base, user=context + "\n\n" + render_links(links)))

    def answer(self, variant: str, q: str, repeat: int) -> None:
        key = f"{variant}_{repeat}"
        if variant == "Revision":
            draft = read(self.run / f"answers/A_{repeat}/{q}.json")
            msg = read(self.run / f"inputs/A/{q}.json")
            msg["user"] = supplement(
                msg["user"], "Проверь и исправь черновик ответа", draft["answer"])
            freeze(self.run / f"inputs/{key}/{q}.json", msg)
        else:
            msg = read(self.run / f"inputs/{variant}/{q}.json")
        data = self.invoke(key, msg, parse_answer)
        freeze(self.run / f"answers/{key}/{q}.json", data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "narrative_p0")
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--stage", choices=("prepare", "extract", "answer", "all"),
                        default="prepare")
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(Path("test_data").resolve()):
        parser.error("Use a test_data subdirectory")
    if len(set(args.cases)) != len(args.cases) or not all(
        re.fullmatch(r"[a-zA-Z0-9_-]+", q) for q in args.cases
    ):
        parser.error("Expected unique case IDs")
    if args.repeats < 1:
        parser.error("Expected positive repetitions")
    prepare(run, args.cases)
    if args.stage == "prepare":
        return
    if args.stage == "answer":
        required = ("inputs/C", "inputs/C_text", "inputs/D", "parsed/events",
                    "parsed/events_text", "parsed/links")
        if any(not (run / folder / f"{q}.json").exists()
               for folder in required for q in args.cases):
            parser.error("Missing event inputs. Use --stage extract or --stage all.")
    if not args.budget or args.budget < 1:
        parser.error("Live mode requires an explicit positive USD budget")
    key = dotenv_values(".env")["DEEPSEEK_API_KEY"]
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    with httpx.Client(timeout=300, headers=headers) as client:
        trial = Trial(run, client, args.budget)
        errors = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = []
            if args.stage in ("extract", "all"):
                for stage in ("events", "events_text"):
                    jobs.extend(pool.submit(trial.extract, stage, q) for q in args.cases)
            if args.stage in ("answer", "all"):
                for arm in ("A", "B", "H1"):
                    for rep in range(1, args.repeats + 1):
                        jobs.extend(pool.submit(trial.answer, arm, q, rep)
                                    for q in args.cases)
            for job in as_completed(jobs):
                if job.exception():
                    errors.append(job.exception())
            if not errors and args.stage in ("answer", "all"):
                more = [pool.submit(trial.answer, arm, q, rep)
                        for rep in range(1, args.repeats + 1)
                        for arm in ("C", "D", "C_text", "Revision")
                        for q in args.cases]
                for job in as_completed(more):
                    if job.exception():
                        errors.append(job.exception())
        print(trial.budget.totals(), flush=True)
        if errors:
            raise RuntimeError(f"{len(errors)} failed jobs") from errors[0]


if __name__ == "__main__":
    main()
