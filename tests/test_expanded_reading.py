"""Synthetic book fixtures with independent chapter and source orders."""

import pytest

from src.agent.services.expanded_reading import ReadingPolicy, expanded_reading
from src.agent.services.search_experiment import Row, size


def inputs() -> tuple[list[Row], dict[int, str]]:
    book = {i: f"Дорога к башне {i}.\n" * 160 for i in range(10)}
    obs = [
        {"hints": {"chapter_ids": [1, 2, 4, 8]}},
        {"hints": {"chapter_ids": [2, 1, 7]}},
        {"input": {"chapter_ids": [2, 1]}},
        {},
        {"selected_items": [], "input": {"hints": {"chapter_ids": [2, 1]}}},
        {
            "selected_items": {
                "relations": [{"chapter_id": i} for i in (2, 3, 7, 3, 4, 5, 6, 8)],
                "chapters": [dict(chapter_id=1, snippet=book[1][:10])],
            }
        },
    ]
    return obs, book


def test_mix_and_graph_never_read_a_duplicate() -> None:
    obs, book = inputs()
    data = expanded_reading(
        "Кто пришёл?", obs, book, book, [], ReadingPolicy("mixed", 4, 3)
    )
    assert data["selected"] == [2, 1, 7, 4]
    assert data["added"] == [3, 5, 6]
    assert data["full"] == [2, 1, 7, 4, 3, 5, 6]


def test_short_pool_stops_and_keeps_initial_order() -> None:
    obs, book = inputs()
    data = expanded_reading(
        "Какая дорога?", obs, book, book, [], ReadingPolicy("mixed", 20)
    )
    assert data["full"] == [2, 1, 7, 4, 8]
    assert data["extra"] == []


def test_windows_are_nested_and_never_erase_scene_evidence() -> None:
    obs, book = inputs()
    args = ("Какая башня?", obs, book, book, [(9, 55, 120)])
    first = expanded_reading(*args, ReadingPolicy("episode", 4, 1))
    more = expanded_reading(*args, ReadingPolicy("episode", 4, 1, 2500))
    assert first["full"] == more["full"]
    assert size(more["intervals"]) == size(first["intervals"]) + size(more["extra"])
    assert size(more["extra"]) <= 2500


def test_reject_stale_preview_and_invalid_policy() -> None:
    obs, book = inputs()
    with pytest.raises(ValueError):
        expanded_reading("Вопрос", obs, book, book, [], ReadingPolicy("episode", -1))
    obs[-1]["selected_items"]["chapters"][0]["snippet"] = "Иная редакция"
    with pytest.raises(ValueError):
        expanded_reading("Вопрос", obs, book, book, [], ReadingPolicy("initial"))
