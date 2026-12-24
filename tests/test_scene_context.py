"""Synthetic fixtures for the experimental scene packing path."""
from typing import Any

from src.agent.services.scene_context import scene_context


def inputs() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    text = "Заговорил рыбак.\n— Маяк!\n— Где?\n— У озера."
    chapters = [{"chapter_id": i, "text": text} for i in [0, 9]]
    hits = [{"chapter_id": i, "field": "text", "start": a, "end": b,
             "snippet": text[a:b]} for i, a, b in [(0, 19, 23), (0, 20, 25), (9, 19, 23)]]
    return chapters, [
        {"tool_name": "chapter_fetch", "selected_items": [{"chapter_id": 0}],
         "context": {"chapters_text": "==== Блок 0 ====\n" + text}},
        {"tool_name": "semantic_search", "source_fragments": hits},
    ]


def test_overlaps_dialogue_and_edition_boundaries() -> None:
    book, observations = inputs()
    context = [{"deterministic_entity_search": "ID героя"}]
    packed, trace = scene_context("Маяк", context, observations, book)
    assert len(trace) == 2
    assert trace[0]["chapter_id"] == 0
    assert trace[0]["hits"] == 2
    assert book[0]["text"] in packed[0]["book_scenes"]
    assert trace[1]["start"] == 19 and trace[1]["end"] == 23
    assert trace[1]["clipped"]
    assert packed[1] == context[0]


def test_reject_stale_offsets_and_report_budget() -> None:
    book, observations = inputs()
    observations[1]["source_fragments"][2]["snippet"] = "Другая редакция"
    original = [{"chapter_fetch": "Сохранённый вход"}]
    packed, trace = scene_context("Маяк", original, observations, book, max_chars=1)
    assert packed == original
    assert [r["reason"] for r in trace] == [
        "not a verified book text span", "scene exceeds remaining budget",
        "no scene fits, kept original",
    ]


def test_omitted_tail_is_not_recovered() -> None:
    book, observations = inputs()
    observations[0]["context"]["chapters_text"] = (
        "==== Блок 0 ====\n" + book[0]["text"][:25] + "\n[... текст обрезан ...]"
    )
    packed, trace = scene_context("Маяк", [], observations, book)
    assert "озера" not in packed[0]["book_scenes"]
    assert trace[0]["end"] == 25
    assert trace[0]["clipped"]


def test_preserve_original_without_spans() -> None:
    original = [{"chapter_fetch": "Текст"}]
    packed, trace = scene_context("Маяк", original, [], [])
    assert original == packed and "original" in trace[-1]["reason"]
