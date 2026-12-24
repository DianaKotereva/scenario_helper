"""Regression tests for the independent, offline retrieval policies."""
from src.agent.services.search_experiment import (
    choose, extend_windows, rank_blocks, size, union,
)


def test_overlaps_are_not_charged_twice() -> None:
    spans = [(4, 0, 3), (4, 1, 4), (7, 0, 5), (4, 4, 7)]
    assert union(spans) == [(4, 0, 7), (7, 0, 5)]
    assert size(spans) == 12


def test_chapter_limits_skip_missing_duplicate_and_oversize() -> None:
    book = {1: "abc", 2: "defgh", 3: "end"}
    selected, trace = choose([1, 0, 2, 2, 3], book, [(1, 0, 3)], 6, 2)
    assert selected == [3]
    assert [s["reason"] for s in trace] == [
        "already covered", "unavailable", "text limit"
    ]


def test_supplement_cannot_jump_edition_or_overflow_budget() -> None:
    book = {2: "Всадник " * 1200, 3: "Искали в другом месте."}
    windows = [(2, 1000, 1100), (2, 950, 1050), (2, 2300, 2600)]
    for mode in ("fixed", "target"):
        extra, _ = extend_windows("Кто искал?", book, windows, 5000, mode, {})
        assert 0 < size(extra) <= 5000
        assert size(extra + windows) == size(extra) + size(windows)
        assert all(c == 2 and 0 <= a < b <= len(book[c]) for c, a, b in extra)


def test_refuse_out_of_pool_suggestions_and_repeated_ids() -> None:
    pool = dict(initial=[1], vector=[1, 2], words=[1, 3],
                graph=[3], linked=[], edges=[3])
    summaries = {i: "Одна сцена" for i in range(1, 5)}
    order, scores = rank_blocks("Сцена", pool, summaries, method="rrf")
    assert order == [3, 2]
    assert scores[3]["rrf"] == 1/62 + 1/61
    order, _ = rank_blocks("Сцена", pool, summaries, method="llm",
                           priority=[4, 1, 2, 2])
    assert order == [2, 3]


def test_continuity_adds_only_in_range_candidates() -> None:
    pool = dict(initial=[2], vector=[2], words=[2], graph=[], linked=[], edges=[])
    summaries = {1: "Тишина.", 2: "Исчез корабль.", 3: "Нашли корабль."}
    plain, _ = rank_blocks("Корабль", pool, summaries, method="graph")
    ranked, _ = rank_blocks("Корабль", pool, summaries, method="graph",
                            scene="episode")
    assert plain == []
    assert ranked == [3, 1]
