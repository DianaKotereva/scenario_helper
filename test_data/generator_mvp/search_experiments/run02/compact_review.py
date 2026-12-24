"""Reuse identical blinded answers, retaining independent grades for novel text."""

from evidence import ROOT
from profiles import read, dump
import sys


def prepare_grades(s: str) -> None:
    original = {
        k: j for p in (ROOT / "grades" / s).glob("*.json") for k, j in read(p).items()
    }
    output = {}
    for path in (ROOT / "blind" / s).glob("*.json"):
        ref = read(path)
        case = read(ROOT / "blind" / (s + "_compact") / path.name)
        assert case["all_sources"] == ref["all_sources"]
        prior = {ans["answer"]: original[k] for k, ans in ref["answers"].items()}
        todo = {}
        for code, x in case["answers"].items():
            if x["answer"] in prior:
                output[code] = prior[x["answer"]]
            else:
                todo[code] = x
        if todo:
            assert len(todo) == 1
            dump(ROOT / "review" / s / path.name, dict(case, answers=todo))
    dump(ROOT / "grades" / (s + "_compact") / "identical.json", output)
    print(s, len(output), len(list((ROOT / "review" / s).glob("*.json"))))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        prepare_grades(s)
