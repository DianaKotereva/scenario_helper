import random
import sys

from profiles import ROOT, dump, read
from scores import score


def packs(split: str, v: str) -> None:
    golden = read(ROOT / "evaluation" / f"{split}.json")
    if (ROOT / "keys" / f"{split}.json").exists():
        raise FileExistsError("Refusing to overwrite an existing blind assignment")
    rng = random.SystemRandom()
    key = {}
    for g in golden:
        n = g["id"]
        where = ROOT / "blind" / split / f"{n}.json"
        cases = []
        for method in ("B0", v):
            for t in range(1, 4):
                series = f"ans_{method}_{t}"
                j = read(ROOT / "shown" / series / f"{n}.json")
                cases.append((series, dict(status=j["status"], answer=j["answer"])))
        rng.shuffle(cases)
        ids = [f"{n}-{i}" for i in range(len(cases))]
        key.update({k: c[0] for k, c in zip(ids, cases)})
        ui = j["ui"]
        support = [
            (h["chapter_id"], h["start"], h["end"]) for h in ui if h["field"] == "text"
        ]
        cids = set(i["chapter_id"] for i in g["spans"])
        evidence = [h for h in ui if h["chapter_id"] in cids]
        event = dict(
            gold=g,
            answers={k: c[1] for k, c in zip(ids, cases)},
            sources=evidence,
            all_sources=ui,
        )
        if not g["negative"]:
            event["shown_match"] = score(g, support)
        dump(where, event)
    dump(ROOT / "keys" / f"{split}.json", key)


if __name__ == "__main__":
    packs(*sys.argv[1:])
