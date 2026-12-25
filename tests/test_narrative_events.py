"""Synthetic evidence and scope checks for the event and link stages."""
import json
from typing import Any

import pytest

from src.agent.services.narrative_events import (
    event_prompt,
    link_prompt,
    parse_events,
    parse_links,
    render_events,
    render_links,
)

BOOK = {17: "Начало.\r\n\r\n  Даль подала знак.\r\nНет ответа.",
        0: "Лёд треснул.\n\nЛёд треснул."}


def event(**kwargs: Any) -> dict[str, Any]:
    return {
        "kind": "action", "block": 17, "paragraphs": [2],
        "description": "Сигнал.", "roles": [{"person": "Даль", "role": "автор"}],
        **kwargs,
    }


def test_prompt_only_reads_selected_sources_and_full_summaries() -> None:
    summaries = {17: "а" * 3000 + "ХВОСТ", 0: "Лёд", 3: "лишнее"}
    hints = {17: "[X] Герой", 3: "из другого блока"}
    msg = event_prompt("Кто?", BOOK, summaries, hints)
    assert set(msg) == {"user", "system"}
    assert summaries[17] in msg["user"]
    assert "[p2]   Даль подала знак." in msg["user"]
    assert msg["user"].count("[p1]") == 2
    assert "[C1] Герой" in msg["user"]
    assert "[X]" not in msg["user"]
    assert "лишнее" not in msg["user"] and hints[3] not in msg["user"]
    assert "Герой" not in event_prompt("Кто?", BOOK, summaries)["user"]


def test_exact_offsets_repeated_text_and_crlf() -> None:
    rows = [event(paragraphs=[3, 2, 3]), event(block=0, roles=[])]
    data = parse_events(json.dumps({"events": rows}), BOOK)
    assert not data["rejected"]
    first, second = data["events"]
    assert [p["paragraph"] for p in first["evidence"]] == [2, 3]
    assert second["evidence"][0]["start"] == BOOK[0].rindex("Лёд")
    for row in data["events"]:
        for span in row["evidence"]:
            text = BOOK[span["block"]]
            assert span["quote"] == text[span["start"]:span["end"]]


def test_unknown_ids_and_incomplete_rows_are_isolated() -> None:
    hints = {17: "[a] Первый\n[b] Второй", 0: "[c] Третий"}
    role = dict(person="Даль", role="автор", entity_id="C1")
    alternatives = dict(role, entity_id=None, alternatives=["C1", "C2"])
    accepted = [event(roles=[role]), event(roles=[alternatives])]
    uncertain = [
        event(roles=[dict(role, entity_id="C3")]),
        event(roles=[dict(role, alternatives=["C1"])]),
        event(roles=[dict(alternatives, alternatives=["C3"])]),
    ]
    bad = [
        event(block=False), event(block=33), event(kind="invalid"),
        event(roles=None), event(roles=[None]), event(description=" "),
        event(paragraphs=[]), event(paragraphs=[True]),
        event(paragraphs=[2, 99]), event(paragraphs=[0]),
    ]
    data = parse_events(json.dumps({"events": accepted + uncertain + bad}), BOOK, hints)
    assert len(data["rejected"]) == len(bad)
    a, b, *retained = data["events"]
    assert len(retained) == len(data["unresolved"]) == 3
    for row in retained:
        assert row["roles"] == [dict(role, entity_id=None, alternatives=[])]
    assert a["roles"][0]["entity_id"] == "a"
    assert b["roles"][0]["alternatives"] == ["a", "b"]
    assert "invalid" not in render_events(data)
    assert "invalid" not in link_prompt("Кто?", data)["user"]


def test_local_card_ids_round_trip_and_are_block_scoped() -> None:
    hints = {17: "[idB] Тёзка\n[idA] Тёзка", 0: "[idB] Человек"}
    prompt = event_prompt("Кто?", BOOK, {17: "", 0: ""}, hints)["user"]
    assert "[C2] Тёзка\n[C1] Тёзка" in prompt
    assert "[C2] Человек" in prompt
    row = dict(person="Тёзка", role="говорит", entity_id="C2")
    sample = json.dumps({"events": [
        event(roles=[row]), event(block=0, roles=[row]),
        event(block=0, roles=[dict(row, entity_id="C1")]),
    ]})
    result = parse_events(sample, BOOK, dict(reversed(list(hints.items()))))
    assert result["card_ids"] == {0: {"C2": "idB"}, 17: {"C1": "idA", "C2": "idB"}}
    assert len(result["unresolved"]) == 1
    assert not result["rejected"]
    assert [r["roles"][0]["entity_id"] for r in result["events"]] == [
        "idB", "idB", None,
    ]


def test_links_only_between_admitted_nodes_with_original_evidence() -> None:
    rows = [event(), event(block=8), event(block=0, roles=[])]
    nodes = parse_events(json.dumps({"events": rows}), BOOK)
    link = dict(source="E1", target="E3", type="before", reason="Затем",
                evidence="fabricated")
    bad = [link, dict(link, source="E2"), dict(link, source="E3"),
           dict(link, type="unknown"), dict(link, reason=None)]
    data = parse_links(json.dumps({"links": [link] + bad}), nodes)
    assert len(data["rejected"]) == len(bad)
    assert len(data["links"]) == 1
    refs = data["links"][0]["evidence"]
    assert refs["E1"][0]["block"] == 17 and refs["E3"][0]["block"] == 0
    assert "fabricated" not in render_links(data)
    assert "unknown" not in render_links(data)


@pytest.mark.parametrize("bad", [
    '{}', '[]', '{"events":[', '{"events":[],"events":[]}', '{"events":null}',
])
def test_malformed_envelopes_fail_closed(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_events(bad, BOOK)
    with pytest.raises(ValueError):
        parse_links(bad.replace("events", "links"), {"events": []})
