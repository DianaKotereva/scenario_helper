"""Compact view for manual assessment. No method keys are loaded here."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def show(n: str) -> None:
    j = read(ROOT / "blind" / f"{n}.json")
    g = j["gold"]
    print(n, g["question"], g["required"], g.get("forbidden"), g.get("notes", ""))
    print(
        "Visible intervals",
        [(a["chapter_id"], a["start"], a["end"]) for a in j["sources"]],
    )
    print(
        "Reference",
        [(a["chapter_id"], a["start"], a["end"], a.get("facts")) for a in g["spans"]],
    )
    for k, x in j["answers"].items():
        print(k, x["answer"])


def grade(n: str, *rows: tuple[str, str, str]) -> None:
    """Save explicit human/Codex labels. Codes F full, V verified, C critical, - partial."""
    card = read(ROOT / "blind" / f"{n}.json")
    size = len(card["gold"]["required"])
    out = {}
    for i, (result, points, reason) in enumerate(rows):
        assert result in {"F", "V", "C", "-"}
        hit = list(range(size)) if points == "*" else [int(k) for k in points]
        assert len(set(hit)) == len(hit) and all(0 <= k < size for k in hit)
        assert reason.strip() and (
            result not in {"F", "V"} or len(hit) == size or card["gold"]["negative"]
        )
        out[f"{n}-{i}"] = {
            "full": result in {"F", "V"},
            "verified": result == "V",
            "critical": result == "C",
            "hit": hit,
            "reason": reason,
        }
    assert out.keys() == card["answers"].keys(), (n, len(rows), len(card["answers"]))
    path = ROOT / "grades" / f"{n}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        show(n)
