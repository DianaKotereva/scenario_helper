from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.config import settings
from src.utils.chapter_search import load_snapshot
from src.utils.graph_search import _load_snapshot_indexes
from src.utils.snapshot_source import snapshot_mode
from tools.agent_eval import run_binary_eval as binary
from tools.preprocess_book.snapshot.schema import SNAPSHOT_FILENAMES
from tools.preprocess_book.snapshot.validator import validate_snapshot
from tools.run_test_basket_with_llm_logs import RunRow, audit_rows


def score(answers: dict[int, str], **kwargs: Any) -> dict[str, Any]:
    return binary._evaluate(
        questions=[binary.QuestionRow(i, str(i), "ref") for i in [1, 2]],
        checks_by_q={i: [binary.CheckRow(i, "x", "test", i % 2, 1)] for i in [1, 2]},
        answers_by_q=answers,
        **kwargs,
    )


def test_abstention_is_not_negative_verdict() -> None:
    empty = score({})
    assert empty["overall_percent"] == 0
    assert empty["answered_questions"] == 0
    assert empty["reviewed_percent"] is None
    assert score({1: "ref", 2: "other"})["overall_percent"] == 0
    assert score({}, self_check=True)["overall_percent"] == 100
    with pytest.raises(ValueError):
        score({1: "ref"}, self_check=True)
    with pytest.raises(ValueError):
        score({3: "extra"})
    result = score(
        {1: "correct", 2: " "},
        verdicts={1: binary.EvalResponse(checks=[binary.CheckEval(check_id="x", passed=1)])},
    )
    assert result["reviewed_percent"] == 100
    assert result["overall_percent"] == 50
    assert result["correct_questions"] == 1
    assert result["correct_question_percent"] == 50
    assert result["missing_answers"] == [2]


@pytest.mark.parametrize("data", [
    '[{"row_id":1,"actual":"ok"}]',
    '[{"question_id":2,"answer":"yes"},{"question_id":2,"answer":"no"}]',
    '{"1":"ok","1":"oops"}',
    '{"1":"yes","01":"no"}',
    '{"1":null}',
])
def test_reject_incompatible_answers(data: str, tmp_path: Path) -> None:
    path = tmp_path / "answers.json"
    path.write_text(data, encoding="utf-8")
    with pytest.raises(ValueError):
        binary._load_answers_json(path)


def test_runner_checks_source_and_coverage() -> None:
    def row(i: int, answer: str = "ok") -> RunRow:
        return RunRow(i, "q", "expected", answer, "unknown", 0, 0, "", "hash")

    rows = [row(1), row(2), row(2), row(4, ""), row(5)]
    report = audit_rows(rows, [1, 2, 3, 4], "hash", {1})
    assert report["answered_rows"] == report["codex_reviewed_rows"] == 1
    assert report["duplicate_rows"] == [2]
    assert report["missing_rows"] == [3]
    assert report["failed_rows"] == [4]
    assert report["extra_rows"] == [5]
    with pytest.raises(ValueError):
        audit_rows(rows, [1], "different")


def write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_summary_cache_tracks_active_edition_and_rejects_invalid_sets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "SNAPSHOT_DIR", str(tmp_path))
    write(tmp_path / "chapters.jsonl", [
        {"chapter_id": i, "text": f"Текст {i}"} for i in (0, 1)
    ])
    write(tmp_path / "entities.jsonl", [{"entity_id": "p", "main_name": "A"}])
    write(tmp_path / "entity_chapter_index.jsonl", [{"entity_id": "p"}])
    write(tmp_path / "relations.jsonl", [])
    assert "chapter_summaries" not in load_snapshot("")
    path = tmp_path / "chapter_summaries.jsonl"
    rows = [{"chapter_id": i, "summary": f"Сцена {i}"} for i in (0, 1)]
    write(path, rows)
    assert load_snapshot("")["chapter_summaries"] == rows
    for bad in (rows[:1], rows + rows, rows + [{"chapter_id": 4, "summary": "Чужая"}]):
        write(path, bad)
        assert snapshot_mode() == "full"
        assert "chapter_summaries" not in load_snapshot("")
    path.write_text("{", encoding="utf-8")
    assert snapshot_mode() == "full"
    assert "chapter_summaries" not in load_snapshot("")


def test_same_edition_even_when_cwd_contains_other_snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    other = tmp_path / "processed_data" / "other" / "snapshot"
    other.mkdir(parents=True)
    write(other / "chapters.jsonl", [{"chapter_id": 0, "text": "B"}])
    current = tmp_path / "chosen"
    monkeypatch.setattr(settings, "SNAPSHOT_DIR", str(current))
    assert snapshot_mode() == "unavailable"
    assert not load_snapshot("")["chapters"]
    assert validate_snapshot(current)["status"] == "fail"
    current.mkdir()
    for name in SNAPSHOT_FILENAMES.values():
        write(current / name, [])
    assert validate_snapshot(current)["status"] == "fail"
    write(current / "chapters.jsonl", [
        {"chapter_id": 0, "text": "one", "title": "Title", "source_id": 0}
    ])
    assert snapshot_mode() == "text_only"
    assert not _load_snapshot_indexes("")["entity_chapter_index"]
    assert load_snapshot("")["chapters"][0]["text"] == "one"
    assert validate_snapshot(current)["status"] == "ok"
    write(current / "entities.jsonl", [{"entity_id": "p", "main_name": "A"}])
    write(current / "entity_chapter_index.jsonl", [{"entity_id": "p"}])
    assert snapshot_mode() == "full"
    assert _load_snapshot_indexes("")["entity_chapter_index"][0]["entity_id"] == "p"
    assert load_snapshot("")["relations_merged"] == []
    write(current / "relations.jsonl", [
        {"source_entity": "missing", "target_entity": "other", "record_type": "merged"}
        for _ in range(3)
    ])
    assert validate_snapshot(current)["merge_checks"]["merged_relation_orphans"] == 3
    monkeypatch.setattr(settings, "SNAPSHOT_DIR", str(other))
    assert load_snapshot("")["chapters"][0]["text"] == "B"
    assert not _load_snapshot_indexes("")["entity_chapter_index"]
    (other / "chapters.jsonl").write_text("broken", encoding="utf-8")
    assert snapshot_mode() == "unavailable"


@pytest.mark.parametrize("line", ["{", "null", "{}"])
def test_validate_selected_projection(tmp_path: Path, line: str) -> None:
    for name in SNAPSHOT_FILENAMES.values():
        write(tmp_path / name, [])
    write(tmp_path / "chapters.jsonl", [
        {"chapter_id": 1, "title": "Title", "text": "chapter", "source_id": 1}
    ])
    assert validate_snapshot(tmp_path)["status"] == "ok"
    (tmp_path / "entities_merged.jsonl").write_text(line, encoding="utf-8")
    assert validate_snapshot(tmp_path)["status"] == "fail"
    assert snapshot_mode(str(tmp_path)) == "text_only"
    write(tmp_path / "relations_merged.jsonl", [
        {"source_entity": "missing", "target_entity": "other", "record_type": "merged"}
        for _ in range(3)
    ])
    assert validate_snapshot(tmp_path)["merge_checks"]["merged_relation_orphans"] == 3


def test_binary_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    import openpyxl

    source = tmp_path / "binary.xlsx"
    book = openpyxl.Workbook()
    book.active.title = "Questions"
    checks = book.create_sheet("BinaryChecks")
    book.active.append(["id", "question", "answer"])
    checks.append(["id", "check", "description", "expected", "weight"])
    for i, weight in enumerate((3, 1), 1):
        book.active.append([i, f"Question {i}", "reference"])
        checks.append([i, "x", "test", 0, weight])
    book.save(source)
    args = ["binary", "--questions-xlsx", str(source), "--output-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", args + ["--self-check", "--run-name", "self"])
    binary.main()
    summary = json.loads(next(tmp_path.glob("self_*/summary.json")).read_text(encoding="utf-8"))
    assert summary["correct_questions"] == 2
    answers = tmp_path / "answers.json"
    answers.write_text('{"1":"candidate"}', encoding="utf-8")
    verdicts = tmp_path / "verdicts.json"
    verdicts.write_text('{"1":{"checks":[{"check_id":"x","passed":0}]}}', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", args + [
        "--answers-json", str(answers), "--codex-verdicts", str(verdicts)
    ])
    binary.main()
    summary = json.loads(next(tmp_path.glob("agent_*/summary.json")).read_text(encoding="utf-8"))
    assert summary["correct_question_percent"] == 50
    assert summary["overall_percent"] == 75
    assert summary["correct_reviewed_percent"] == 100
    with pytest.raises(SystemExit):
        monkeypatch.setattr(sys, "argv", args + ["--force-llm"])
        binary.main()
