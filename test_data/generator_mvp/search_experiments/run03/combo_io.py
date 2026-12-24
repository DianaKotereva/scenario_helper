"""Shared experiment budget, archived per-attempt inputs and raw text."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from time import monotonic, sleep

import httpx
from profiles import KEYS, dump, read
from profiles import ROOT as HIST

from tools.agent_eval.generator_replay import Budget, request_body, run_call

__all__ = ["HIST", "dump"]

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "run02"
SPLITS = ("dev", "known", "val", "test")
CAP = 29
LEDGER = Budget(ROOT / "ledger.sqlite", CAP)
LOCK = Lock()


def cases() -> list[str]:
    return [i["id"] for s in SPLITS for i in read(BASE / "inputs" / f"{s}.json")]


def batch(fn: Callable[[str], None], items: list[str], workers: int = 12) -> None:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fn, items))


def ask(series: str, message: dict, retry: bool = True) -> str:
    loc = ROOT / "calls" / series
    loc.mkdir(exist_ok=True, parents=True)
    target = loc / message["id"]
    payload = request_body(message)
    if target.exists() and not (target / "call.json").exists():
        with sqlite3.connect(LEDGER.path) as db:
            row = db.execute(
                "SELECT id FROM calls WHERE id=?", (series + "/" + target.name,)
            ).fetchone()
        if row or read(target / "request.json") != payload:
            raise RuntimeError("Cannot replay an unaccounted attempt")
        return ask(series + "_unreserved", message, retry)
    if not target.exists():
        reserve = (
            len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) + 2048
        ) * 3e-7 + 0.0036
        deadline = monotonic() + 180
        while True:
            with LOCK:
                total = LEDGER.totals()
                if sum(total.values()) + reserve < CAP:
                    break
                if not total["pending_usd"] or monotonic() > deadline:
                    raise ValueError("No funding for another reservation")
            sleep(1)
        with httpx.Client(
            timeout=160,
            headers={
                "Authorization": "Bearer " + KEYS["DEEPSEEK_API_KEY"],
                "Content-Type": "application/json",
            },
        ) as client:
            try:
                run_call(message, loc, LEDGER, client)
            except ValueError as exc:
                if str(exc) != "Shared budget exhausted" or series.endswith(
                    "_unreserved"
                ):
                    raise
                return ask(series, message, retry)
    assert read(target / "request.json") == payload
    result = read(target / "call.json")
    if result["status"] != "received":
        if retry and result.get("http") in (None, 429, 502, 503, 504):
            return ask(series + "_transport", message, retry=False)
        raise RuntimeError(
            (series, message["id"], result.get("http"), result.get("failure"))
        )
    return (target / "raw.txt").read_text(encoding="utf-8")
