"""Blind narrative answers against frozen reader excerpts, outside generation."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

Row = dict[str, Any]


def _read(path: Path) -> Row:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object at {path}")
    return value


def _sources(sample: Row, gold: Row) -> list[Row]:
    if sample["gold"]["question"] != gold["question"]:
        raise ValueError("Question differs from frozen reader sample")
    sources = []
    for row in sample["all_sources"]:
        if row["field"] != "text":
            raise ValueError("Expected reader excerpts from the original text")
        if (row["start"] < 0 or not row["snippet"]
                or row["end"] - row["start"] != len(row["snippet"])):
            raise ValueError("Invalid reader excerpt offsets")
        sources.append({k: row[k] for k in (
            "chapter_id", "field", "start", "end", "snippet"
        )})
    return sources


def _assign(
    qid: str, inputs: dict[str, Row], previous: dict[str, str] | None,
) -> tuple[dict[str, Row], dict[str, str]]:
    groups: dict[tuple[str, str], list[str]] = {}
    for arm, row in inputs.items():
        status, answer = row["status"], row["answer"]
        if row["id"] != qid or status not in {"ok", "no_evidence", "error"}:
            raise ValueError(f"Invalid ID or status for {qid}")
        if not isinstance(answer, str) or (status == "ok" and not answer.strip()):
            raise ValueError(f"Invalid answer for {qid}")
        groups.setdefault((status, answer), []).append(arm)

    items = list(groups.items())
    random.SystemRandom().shuffle(items)
    if previous is not None and set(previous) != set(inputs):
        raise ValueError(f"Changed arms for {qid}")
    answers, keys = {}, {}
    for index, ((status, answer), arms) in enumerate(items):
        code = previous[arms[0]] if previous else f"{qid}-{index}"
        answers[code] = {"status": status, "answer": answer}
        keys.update(dict.fromkeys(arms, code))
    expected = {f"{qid}-{i}" for i in range(len(groups))}
    if set(answers) != expected or (previous is not None and previous != keys):
        raise ValueError(f"Inconsistent blind assignment for {qid}")
    return answers, keys


def blind(run: Path, source_dir: Path, *, arms: list[str] | None = None) -> None:
    """Keep arm keys private and reuse unchanged assignments on restarts.

    Each answer directory represents one arm and one repeat. Visible excerpts
    are fixed across all arms. The reference is used only at assessment time.
    """
    gold = _read(run / "evaluation" / "gold.json")
    root = run / "answers"
    if arms is None:
        arms = sorted(p.name for p in root.iterdir() if p.is_dir())
    if not gold or not arms or len(set(arms)) != len(arms):
        raise ValueError("Expected questions and distinct arms")
    for name in [*gold, *arms]:
        if not re.fullmatch(r"[\w.-]+", name) or name in {".", ".."}:
            raise ValueError("Invalid question or arm name")
    pending: dict[Path, Row] = {}
    for qid, reference in gold.items():
        key_path = run / "keys" / f"{qid}.json"
        card_path = run / "blind" / f"{qid}.json"
        if card_path.exists() and not key_path.exists():
            raise ValueError(f"Missing blind key for {qid}")
        previous = _read(key_path) if key_path.exists() else None
        rows = {arm: _read(root / arm / f"{qid}.json") for arm in arms}
        answers, keys = _assign(qid, rows, previous)
        sources = _sources(_read(source_dir / f"{qid}.json"), reference)
        chapters = {s["chapter_id"] for s in reference["spans"]}
        card = {
            "gold": reference,
            "answers": answers,
            "sources": [s for s in sources if s["chapter_id"] in chapters],
            "all_sources": sources,
        }
        if previous is None:
            pending[key_path] = keys
        if not card_path.exists():
            pending[card_path] = card
        elif _read(card_path) != card:
            raise ValueError(f"Blind card changed for {qid}")
    for path, data in pending.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(data, out, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--arm", action="append", dest="arms")
    args = parser.parse_args()
    blind(args.run, args.source_dir, arms=args.arms)
