"""One exploratory ablation. Earlier outputs are immutable."""

from prepare import make, POLICIES, ROOT, ReadingPolicy, read
from blind_sets import blind
import sys


def compact(stage: str) -> None:
    splits = ["dev", "known", "test"]
    if stage == "prepare":
        POLICIES.clear()
        POLICIES["Scene17"] = ReadingPolicy("episode", 17)
        for s in splits:
            for i in read(ROOT / "inputs" / f"{s}.json"):
                make(i["id"])
    elif stage == "blind":
        for s in splits:
            if not (ROOT / "keys" / f"{s}_compact.json").exists():
                blind(s, ["Scene17", "Scene20", "B0_live"], s + "_compact")
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    compact(sys.argv[1])
