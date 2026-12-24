"""Single round, source integrity, control and technical stop conditions."""
import json
from unittest.mock import Mock

import pytest

from src.agent.services.search_experiment import Row
from src.agent.services.search_gap import parse_plan, second_round

BOOK = {6: "ABCDEFGHIJKLMNO", 7: "ABCDEFG"}


def hit(text: str, cid: int = 6, source: str = "book") -> Row:
    return {
        "_id": f"{cid}-{text}", "_score": 0.1,
        "_source": {
            "metadata": {"source": source, "source_id": cid, "chapter_id": cid},
            "text": "passage: " + text,
        },
    }


def test_control_and_rewrite_have_same_limits() -> None:
    question = "Who spoke?"
    plan = parse_plan(
        '{"proven":"speech","missing":"speaker","query":"Find speaker"}',
        question,
    )
    for query in (question, plan["query"]):
        tool = Mock(return_value={"hits": {"hits": [
            hit("ABCDEFGHIJ"), hit("ABC"), hit("IJKLMNO"), hit("KL"),
            hit("ABCDEFG", 7),
        ]}})
        result = second_round(query, BOOK, [(6, 2, 4), (6, 6, 8)], tool, limit=8)
        tool.assert_called_once_with(query, 80)
        assert result["extra"] == [(6, 0, 2), (6, 4, 6), (6, 8, 12)]
        assert result["chars"] == 8 and result["left"] == 0
        assert [r["reason"] for r in result["trace"]] == [
            "selected", "covered", "budget", "selected", "budget",
        ]


@pytest.mark.parametrize("query,stop", [
    ("", "planner_stop"), ("  who SPOKE!", "no_new_query"),
])
def test_no_repeat(query: str, stop: str) -> None:
    raw = json.dumps(dict(proven="none", missing="uncertain", query=query))
    plan = parse_plan(raw, "Who spoke?")
    tool = Mock()
    result = second_round(plan["query"], BOOK, [], tool, stop=plan["stop"])
    assert result["stop"] == stop and result["extra"] == []
    tool.assert_not_called()


def test_no_budget_no_search() -> None:
    tool = Mock()
    result = second_round("question", BOOK, [], tool, limit=0)
    assert result["stop"] == "budget" and not result["extra"]
    tool.assert_not_called()


@pytest.mark.parametrize("raw", ["{}", "junk", '{"query":42}'])
def test_invalid_plan(raw: str) -> None:
    with pytest.raises(ValueError):
        parse_plan(raw, "question")


@pytest.mark.parametrize("response,stop", [
    (TimeoutError(), "tool_error"), ({"timed_out": True}, "tool_error"),
    ({"hits": {"hits": []}}, "empty"),
    ({"hits": {"hits": [hit("AB")]}}, "no_new_text"),
    ({"hits": {"hits": [
        hit("CDEF", source="relations"), hit("UNKNOWN"), hit("XYZ", 100),
    ]}}, "tool_error"),
])
def test_single_attempt_preserves_evidence(response: Row | Exception, stop: str) -> None:
    tool = Mock(side_effect=[response])
    occupied = [(6, 0, 2)]
    result = second_round("question", BOOK, occupied, tool)
    tool.assert_called_once()
    assert result["stop"] == stop and not result["extra"]
    assert bool(result["error"]) == (stop == "tool_error")
    assert occupied == [(6, 0, 2)]


def test_same_words_different_locations() -> None:
    tool = Mock(return_value={"hits": {"hits": [hit("AB"), hit("AB", 7)]}})
    result = second_round("question", {6: "AB-AB", 7: "AB"}, [], tool)
    assert result["trace"][0]["reason"] == "unverified_source"
    assert result["extra"] == [(7, 0, 2)]
