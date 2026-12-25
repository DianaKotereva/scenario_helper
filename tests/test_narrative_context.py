"""Verify that each intervention changes only the intended data."""
from pathlib import Path

import httpx
import pytest

from src.agent.services.narrative_context import (
    graph_hints, ordered_readings, supplement,
)
from tools.agent_eval.generator_replay import Budget, run_call


def test_order_swaps_only_full_readings() -> None:
    book = {9: "Текст.\n\nЕщё.", 1: "Глава."}
    old = "==== Блок 9 ====\n" + book[9]
    new = "==== Блок 1 ====\n" + book[1]
    user = "Вопрос\n" + old + "\nподсказки\n" + new + "\nхвост"
    assert ordered_readings(user, book) == (
        "Вопрос\n" + new + "\nподсказки\n" + old + "\nхвост"
    )
    with pytest.raises(ValueError):
        ordered_readings(user + old, book)
    with pytest.raises(ValueError):
        ordered_readings(user.replace(old, "только отрывок"), book)
    assert supplement(user, "Материалы", "событие").startswith(user)


def test_graph_hints_keep_blocks_separate() -> None:
    entities = [dict(
        entity_id="a", main_name="Даль", classification="персонаж",
        profile_summary="Утечка", alt_names=["Утечка"],
        actions_by_chapter=[
            dict(chapter_id=8, summary="Встретила гостя"),
            dict(chapter_id=9, summary="Утечка"),
        ],
    )]
    rel = dict(source_entity="Даль", target_entity="Гость")
    relations = [dict(rel, chapter_id=8, description="Встреча"),
                 dict(rel, chapter_id=9, description="Утечка")]
    hints = graph_hints("Кого встретила Даль?", [8, 1], entities, relations)
    assert hints[1] == ""
    assert "Встретила гостя" in hints[8] and "Встреча" in hints[8]
    assert "Утечка" not in str(hints)


def test_raw_http_payload_and_reservation(tmp_path: Path) -> None:
    item = dict(id="sample", system="rules", user="text")
    budget = Budget(tmp_path / "ledger.sqlite", 1)
    invalid = httpx.Response(200, content=b"partial")
    with httpx.Client(transport=httpx.MockTransport(lambda req: invalid)) as api:
        run_call(item, tmp_path, budget, api, max_output=8192,
                 archive_response=True)
        assert (tmp_path / "sample/response.json").read_bytes() == b"partial"
        assert budget.totals()["pending_usd"] > 8192 * 1.2e-6
        with pytest.raises(ValueError, match="budget"):
            run_call(dict(item, id="failed"), tmp_path, budget, api,
                     max_output=1_000_000)
        assert not (tmp_path / "failed").exists()
