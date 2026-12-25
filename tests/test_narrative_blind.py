"""The grader receives no arm metadata and cannot lose an assignment."""

import json
from pathlib import Path
from typing import Any

import pytest

from tools.agent_eval.narrative_blind import blind


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def run(tmp_path: Path) -> Path:
    question = "Кто зажёг маяк?"
    gold = {"question": question, "required": ["Смотритель"],
            "spans": [{"chapter_id": 8}]}
    _write(tmp_path / "evaluation/gold.json", {"story": gold})
    _write(tmp_path / "source/story.json", {
        "gold": {"question": question, "notes": "old_notes"},
        "answers": {"previous_arm": "old_answer"},
        "all_sources": [
            {"chapter_id": i, "field": "text", "start": 2, "end": 6,
             "snippet": "Маяк", "method": "secret_origin"}
            for i in [3, 8]
        ],
    })
    for arm, answer in [("control", "Смотритель."), ("control_repeat", "Смотритель."),
                        ("other", "Моряк.")]:
        _write(tmp_path / "answers" / arm / "story.json", {
            "id": "story", "answer": answer, "status": "ok",
            "attempts": [arm], "method": arm,
        })
    return tmp_path


def test_blinded_sources_grouping_and_restart(run: Path) -> None:
    blind(run, run / "source")
    path = run / "blind/story.json"
    text = path.read_text(encoding="utf-8")
    assert not any(m in text for m in (
        "control", "other", "secret_origin", "old_answer", "old_notes", "attempts",
    ))
    card, keys = _read(path), _read(run / "keys/story.json")
    assert len(card["answers"]) == 2
    assert keys["control"] == keys["control_repeat"] != keys["other"]
    assert card["answers"][keys["other"]] == {"answer": "Моряк.", "status": "ok"}
    assert [s["chapter_id"] for s in card["sources"]] == [8]
    assert len(card["all_sources"]) == 2
    blind(run, run / "source")
    assert path.read_text(encoding="utf-8") == text
    _write(run / "answers/other/story.json", {
        "id": "story", "answer": "Изменение.", "status": "ok",
    })
    with pytest.raises(ValueError, match="changed"):
        blind(run, run / "source")
    assert path.read_text(encoding="utf-8") == text


def test_invalid_or_missing_data_prevents_blinding(run: Path) -> None:
    with pytest.raises(FileNotFoundError):
        blind(run, run / "source", arms=["control", "missing"])
    sample = _read(run / "source/story.json")
    sample["all_sources"][0]["end"] += 1
    _write(run / "source/story.json", sample)
    with pytest.raises(ValueError, match="offset"):
        blind(run, run / "source")
    assert not (run / "keys").exists()
    assert not (run / "blind").exists()
