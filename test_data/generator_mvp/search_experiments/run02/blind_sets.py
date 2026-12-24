"""Separate order key, with the same visible sources for every answer."""

import random
import sys
from evidence import ROOT, gold
from profiles import read, dump


def blind(s: str, arms: list[str], tag: str) -> None:
    key = {}
    path = ROOT / "keys" / f"{tag}.json"
    if path.exists():
        raise FileExistsError(path)
    labels = gold(s)
    for n, g in labels.items():
        methods = arms.copy()
        random.SystemRandom().shuffle(methods)
        answers = {}
        ui = None
        for i, v in enumerate(methods):
            code = f"{n}-{i}"
            key[code] = v
            j = read(ROOT / "shown" / v / f"{n}.json")
            if ui is None:
                ui = j["ui"]
            assert ui == j["ui"]
            answers[code] = dict(answer=j["answer"], status=j["status"])
        cids = {x["chapter_id"] for x in g["spans"]}
        dump(
            ROOT / "blind" / tag / f"{n}.json",
            dict(
                gold=g,
                answers=answers,
                all_sources=ui,
                sources=[f for f in ui if f["chapter_id"] in cids],
            ),
        )
    dump(path, key)
    print(tag, len(key))


if __name__ == "__main__":
    arms = ["B0_live", "Graph10", "Mix20", "Scene20", "Both30", "Window30"]
    for s in sys.argv[1:]:
        if ":" in s:
            name, candidate = s.split(":")
            blind(
                name,
                [v + "_" + k for k in ("r2", "r3") for v in ("B0", candidate)],
                name + "_rep",
            )
        else:
            blind(s, arms, s)
