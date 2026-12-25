"""Join blinded Codex grades to narrative arms after the review is complete."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tools.agent_eval.narrative_audit import audit, read, require

Row = dict[str, Any]


def subset(values: list[Any], allowed: set[Any], path: Path) -> None:
    require(len(values) == len(set(values)) and set(values) <= allowed, path)


def score(grade: Row, ref: Row, path: Path) -> Row:
    story = ref["narrative"]
    events = {k for k, v in story["events"].items() if v["status"] == "required"}
    links = {i for i, v in enumerate(story["directed_links"])
             if v["status"] == "required"}
    facts = set(range(len(ref["required"])))
    subset(grade["hit"], facts, path)
    subset(grade["miss_events"], events, path)
    subset(grade["miss_links"], links, path)
    require(type(grade["critical"]) is bool and type(grade["verified"]) is bool, path)
    require(bool(grade["reason"].strip()), path)
    complete = not grade["critical"] and len(grade["hit"]) == len(facts)
    full = complete and not grade["miss_events"] and not grade["miss_links"]
    require(not grade["verified"] or full, path)
    covered = events.difference(grade["miss_events"])
    transitions = links.difference(grade["miss_links"])
    edges = story["directed_links"]
    both = sum(
        {edges[i]["source"], edges[i]["target"]} <= covered
        for i in transitions
    )
    return dict(points=len(grade["hit"]), events=len(covered),
                links=len(transitions), links_with_both_events=both,
                complete=complete, full=full, verified=grade["verified"],
                critical=grade["critical"])


def summarize(run: Path, repeats: int) -> Row:
    checks = audit(run, repeats)
    require(not checks["outstanding"], run)
    details: dict[str, Row] = defaultdict(dict)
    total: dict[str, Counter] = defaultdict(Counter)
    variants: dict[str, Counter] = defaultdict(Counter)
    for q, ref in read(run / "evaluation/gold.json").items():
        path = run / f"grades/{q}.json"
        grades = read(path)
        keys = read(run / f"keys/{q}.json")
        blind = read(run / f"blind/{q}.json")
        require(set(grades) == set(keys.values()) == set(blind["answers"]), path)
        require(blind["gold"] == ref, path)
        require(set(keys) == {p.name for p in (run / "answers").iterdir()
                              if p.is_dir()}, path)
        for arm, code in keys.items():
            row = read(run / f"answers/{arm}/{q}.json")
            require(blind["answers"][code] == {
                k: row[k] for k in ("answer", "status")
            }, path)
            metrics = score(grades[code], ref, path)
            details[q][arm] = dict(code=code, metrics=metrics, grade=grades[code])
            total[arm].update(metrics)
            variants[arm.rsplit("_", 1)[0]].update(metrics)
    return dict(totals=variants, by_repeat=total, cases=details, audit=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run, args.repeats), indent=2, ensure_ascii=False))
