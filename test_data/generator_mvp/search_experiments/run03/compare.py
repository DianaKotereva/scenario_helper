"""Paired analysis over questions. Count each prompted response only once per arm."""

from __future__ import annotations

import sys
from collections import Counter

from combo_io import BASE, ROOT, SPLITS, cases, dump, read
from evidence import gold, score
from pairs import paired

LABELS = {n: g for s in SPLITS for n, g in gold(s).items()}
POS = {n: g for n, g in LABELS.items() if not g["negative"]}


def selection() -> None:
    result = {}
    for v in read(ROOT / "plan.json")["variants"]:
        summary = Counter()
        changes = {}
        rows = {}
        for n in cases():
            data = read(ROOT / "selection" / v / f"{n}.json")
            base = read(BASE / "selection/Scene20" / f"{n}.json")
            moves = set(data["full"]) != set(base["full"])
            summary.update(
                changed_set=moves,
                changed_order_only=not moves and data["full"] != base["full"],
                changed_message=not data["same"],
                reads=len(data["full"]),
                chars=data["chars"],
            )
            if n not in POS:
                continue
            x = score(POS[n], data["intervals"])
            y = score(POS[n], base["intervals"])
            rows[n] = x
            summary.update(full=x["ok"], found=x["yes"])
            if x["details"] != y["details"]:
                changes[n] = [
                    (i, a, b)
                    for i, (a, b) in enumerate(zip(y["details"], x["details"]))
                    if a != b
                ]
        result[v] = {"summary": dict(summary), "changes": changes, "rows": rows}
        print(
            v,
            summary["full"],
            summary["found"],
            summary["changed_set"],
            summary["changed_order_only"],
            summary["changed_message"],
            round(summary["chars"] / 76),
            changes,
        )
    dump(ROOT / "metrics" / "search.json", result)


def analyze(decisions: dict, filename: str) -> None:
    arms = list(read(ROOT / "keys" / f"{cases()[0]}.json"))
    rows = {v: {} for v in arms}
    for n in LABELS:
        keys = read(ROOT / "keys" / f"{n}.json")
        labels = read(ROOT / "grades" / f"{n}.json")
        assert set(labels) == set(keys.values()) and set(arms) == keys.keys()
        for v in arms:
            grade = decisions.get(keys[v], labels[keys[v]])
            assert not grade["verified"] or grade["full"]
            assert not grade["critical"] or not grade["full"]
            rows[v][n] = dict(grade, code=keys[v], points=len(grade["hit"]))
    output = {}
    for s in ["total", *SPLITS]:
        names = (
            [i["id"] for i in read(BASE / "inputs" / f"{s}.json")]
            if s != "total"
            else cases()
        )
        metrics = {}
        for v in arms:
            counts = {
                k: sum(int(rows[v][n][k]) for n in names if n in POS)
                for k in ("full", "verified", "critical", "points")
            }
            counts["negative"] = sum(rows[v][n]["full"] for n in names if n not in POS)
            metrics[v] = counts
            print(s, v, *counts.values())
        output[s] = metrics
    delta = {}
    for v in arms:
        if v == "Scene20":
            continue
        control = (
            ["Scene20"]
            + (["Identity"] if v == "IdentityGap" else [])
            + (["NoGraphRank"] if v == "NoGraph" else [])
        )
        for ref in control:
            delta[v + " vs " + ref] = {
                k: paired(
                    {n: int(rows[v][n][k]) - int(rows[ref][n][k]) for n in POS}, LABELS
                )
                for k in ("full", "verified", "critical", "points")
            }
    dump(
        ROOT / "metrics" / filename,
        {"summary": output, "pairs": delta, "answers": rows},
    )


if __name__ == "__main__":
    if "search" in sys.argv:
        selection()
    if "answers" in sys.argv:
        analyze({}, "primary.json")
        decisions = read(ROOT / "checks/arbitration.json")
        analyze(decisions, "answers.json")
