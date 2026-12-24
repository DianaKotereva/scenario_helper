"""One fresh answer per arm, plus optional paired repeats. Never grade archives."""

from pathlib import Path
import sys
import random
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import sleep
import httpx
import collect  # noqa: F401
from profiles import ROOT as PREV, KEYS, read, dump, sha
from tools.agent_eval.generator_replay import Budget, run_call, request_body
from src.agent.prompts.final_answer_prompt import answer_parser, AnswerFormatError

ROOT = Path(__file__).resolve().parent
LIMIT = 30
ledger = Budget(ROOT / "ledger.sqlite", LIMIT)
lock = Lock()


def one(v: str, n: str) -> None:
    if v == "B0":
        raise ValueError("Use B0_live for fresh baseline runs")
    path = ROOT / "shown" / v / f"{n}.json"
    if path.exists():
        return
    method = v.split("_")[0]
    msg = read(ROOT / "messages" / method / f"{n}.json")
    assert sha(msg["user"]) == read(ROOT / "selection" / method / f"{n}.json")["hash"]
    ui = read(PREV / "retrieval/B0" / f"{n}.json")["ui"]
    out = dict(answer="", status="error", attempts=[], ui=ui)
    for k in range(2):
        series = v + ("_retry" if k else "")
        loc = ROOT / "calls" / series
        loc.mkdir(exist_ok=True, parents=True)
        target = loc / n
        if not target.exists():
            assert v != "B0"
            want = (
                len(json.dumps(request_body(msg), ensure_ascii=False).encode("utf-8"))
                + 2048
            ) * 3e-7 + 0.0036
            while True:
                with lock:
                    summary = ledger.totals()
                    room = LIMIT - sum(summary.values())
                    if room > want + 0.0001:
                        break
                    if summary["pending_usd"] < 0.01:
                        raise ValueError("Insufficient budget for full reservation")
                sleep(0.8)
            with httpx.Client(
                timeout=150,
                headers={
                    "Authorization": "Bearer " + KEYS["DEEPSEEK_API_KEY"],
                    "Content-Type": "application/json",
                },
            ) as client:
                run_call(msg, loc, ledger, client)
        assert read(target / "request.json") == request_body(msg)
        call = read(target / "call.json")
        out["attempts"].append(str(target.relative_to(PREV.parents[1])))
        if call["status"] != "received":
            out["failure"] = call.get("failure", call.get("http"))
            break
        try:
            ans = answer_parser.invoke((target / "raw.txt").read_text(encoding="utf-8"))
        except AnswerFormatError:
            continue
        out.update(
            answer=ans.final_answer.strip(),
            status="ok" if ans.has_evidence else "no_evidence",
        )
        break
    dump(path, out)
    print(n, v, out["status"], call.get("usage", {}).get("prompt_tokens"), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        variant = "Window30"
        key = max(
            read(ROOT / "inputs/dev.json"),
            key=lambda x: read(ROOT / "selection" / variant / (x["id"] + ".json"))[
                "length"
            ],
        )
        one(variant, key["id"])
    else:
        items = read(ROOT / "inputs" / f"{sys.argv[1]}.json")
        arms = sys.argv[2:] or [
            "B0_live" if v == "B0" else v for v in read(ROOT / "plan.json")["variants"]
        ]
        jobs = [(v, i["id"]) for i in items for v in arms]
        random.Random(253).shuffle(jobs)
        with ThreadPoolExecutor(3 if "Scene17" in arms else 10) as pool:
            tasks = [pool.submit(one, *job) for job in jobs]
            for t in tasks:
                t.result()
    print(ledger.totals())
