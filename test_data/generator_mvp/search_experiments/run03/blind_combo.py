"""One blinded card per distinct answer + visible sources, independent of method."""

from __future__ import annotations

import random

from combo_io import BASE, ROOT, SPLITS, dump, read


def blind() -> None:
    for s in SPLITS:
        for record in read(BASE / "inputs" / f"{s}.json"):
            n = record["id"]
            sample = read(BASE / "blind" / s / f"{n}.json")
            mapping = read(ROOT / "reuse" / f"{n}.json")
            previous = ROOT / "blind" / f"{n}.json"
            if previous.exists():
                answers = read(previous)["answers"]
            else:
                answers = {}
            rows = {}
            for v, owner in mapping.items():
                target = ROOT / "shown" / owner / f"{n}.json"
                if not target.exists():
                    break
                data = read(target)
                key = data["status"], data["answer"]
                rows.setdefault(key, []).append(v)
            else:
                keys = {}
                items = list(rows)
                random.SystemRandom().shuffle(items)
                for status, answer in items:
                    data = {"answer": answer, "status": status}
                    code = next(
                        (k for k, x in answers.items() if x == data),
                        f"{n}-{len(answers)}",
                    )
                    answers[code] = data
                    for v in rows[(status, answer)]:
                        keys[v] = code
                assert len(items) == len(answers)
                dump(previous, dict(sample, answers=answers))
                dump(ROOT / "keys" / f"{n}.json", keys)
    print("Ready", len(list((ROOT / "keys").glob("*.json"))))


if __name__ == "__main__":
    blind()
