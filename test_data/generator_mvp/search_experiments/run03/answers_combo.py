"""One fresh generation per distinct input. Identical policies share one draw."""

from __future__ import annotations

import random
import sys

import collect  # noqa: F401
from combo_io import LEDGER, ROOT, ask, batch, cases, dump, read
from profiles import sha

from src.agent.prompts.final_answer_prompt import AnswerFormatError, answer_parser


def produce(key: str) -> None:
    method, n = key.split("/")
    msg = read(ROOT / "messages" / method / f"{n}.json")
    assert sha(msg["user"]) == read(ROOT / "selection" / method / f"{n}.json")["hash"]
    item = {"answer": "", "status": "error", "attempts": []}
    for attempt in ("", "_retry"):
        folder = "answer" + method + attempt
        raw = ask(folder, msg)
        item["attempts"].append(folder)
        try:
            ans = answer_parser.invoke(raw)
        except AnswerFormatError:
            continue
        item.update(
            answer=ans.final_answer.strip(),
            status="ok" if ans.has_evidence else "no_evidence",
        )
        break
    dump(ROOT / "shown" / method / f"{n}.json", item)


def run(arms: list[str]) -> None:
    tasks = []
    for n in cases():
        seen = {}
        path = ROOT / "reuse" / f"{n}.json"
        owners = read(path) if path.exists() else {}
        for v in list(dict.fromkeys([*owners, *arms])):
            h = read(ROOT / "selection" / v / f"{n}.json")["hash"]
            owner = seen.setdefault(h, v)
            assert owners.setdefault(v, owner) == owner
            if owner == v and not (ROOT / "shown" / v / f"{n}.json").exists():
                tasks.append(v + "/" + n)
        dump(path, owners)
    random.Random(225).shuffle(tasks)
    print("New generations", len(tasks), flush=True)
    batch(produce, tasks, workers=2 if len(tasks) < 70 else 16)
    print(LEDGER.totals())


if __name__ == "__main__":
    run(sys.argv[1:])
