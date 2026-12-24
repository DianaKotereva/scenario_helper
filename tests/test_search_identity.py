"""Offline H4 cases. All participants and facts are synthetic."""
from copy import deepcopy
from typing import Any

import pytest

from src.agent.services.graph_cards import graph_context
from src.agent.services.search_identity import identity_search


def sample() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    index = [
        dict(entity_id="a", main_name="Валентин", chapters=[2], mentions_count=4,
             confirmed_aliases=["Ренар"], aliases=["Ренар"]),
        dict(entity_id="b", main_name="Дарина", chapters=[1]),
        dict(entity_id="c", main_name="Валентин", chapters=[4]),
        dict(entity_id=None, main_name="Артур", chapters=[0], summary="Уехал."),
        dict(entity_id="w", main_name="Лимон", chapters=[3], aliases=["Артур", "юноша"]),
    ]
    edges = [
        ("other", "Валентин", "Лимон", "Валентин спорит с Лимоном."),
        ("reply", "Дарина", "Валентин", "Дарина спасла Валентина вечером."),
        ("help", "Валентин", "Дарина", "Валентин спас Дарину утром."),
        ("witness", "Лимон", "Валентин", "Лимон видел, как Валентин спас Дарину."),
        ("local", "Артур", "Лимон", "Они спорят."),
    ]
    graph = {
        "entity_chapter_index": index,
        "entities_merged": [
            dict(entity_id=r["entity_id"], main_name=r["main_name"],
                 chapter_ids=r["chapters"], summary=r.get("summary")) for r in index
        ],
        "relations_merged": [
            dict(relation_id=rid, source_entity=a, target_entity=b,
                 type="связь", chapter_id=i, description=desc)
            for i, (rid, a, b, desc) in enumerate(edges)
        ],
        "chapters": [dict(chapter_id=i, text=f"Сцена {i}.") for i in range(len(edges))],
    }
    initial = [
        {"input": {"hints": {}, "top_k": 10}, "selected_items": index[:1]},
        {"input": {"hints": {"entity_ids": ["a"], "entity_names": ["Валентин"]},
                   "limits": {"max_relations": 2}}},
    ]
    return graph, initial


@pytest.mark.parametrize("names", [True, False])
def test_controlled_variants(names: bool) -> None:
    snap, source = sample()
    backup = deepcopy((snap, source))
    old, new = (
        identity_search("Как Валентин спас Дарину утром?", snap,
                        names=names, relations=flag, original=source)
        for flag in (False, True)
    )
    assert old["entities"] == new["entities"]
    if not names:
        assert old["entities"] == source[0]["selected_items"]
    assert old["graph"]["entities"] == new["graph"]["entities"]
    assert len(old["graph"]["relations"]) == len(new["graph"]["relations"])
    assert {x["ref"] for x in old["trace"]["relations"]} == {
        x["ref"] for x in new["trace"]["relations"]
    }
    assert (snap, source) == backup
    assert new["graph"]["relations"][0]["relation_id"] == "help"
    assert new["trace"]["relations"][0]["reason"]["time"]
    if names:
        reason = new["trace"]["relations"][0]["reason"]
        assert reason["pair"] and reason["direction_hint"]
        witness = next(x for x in new["trace"]["relations"] if x["ref"] == "witness")
        assert witness["reason"]["indirect"]


def test_separate_candidate_ids_and_case() -> None:
    snap, source = sample()
    for question in ("Валентин и Дарина", "Дарины и Валентина"):
        result = identity_search(question, snap, names=True, relations=True, original=source)
        assert {e["entity_id"] for e in result["entities"]} == {"a", "b", "c"}
        assert {e["entity_id"] for e in result["entities"][:2]} & {"b"}
        card = graph_context(question, result["entities"], snap)
        assert card["entities_text"].count("Кандидат Валентин") == 2
        if "Валентина" in question:
            assert result["trace"]["names"][0]["kind"] == "inflection"
    alias = identity_search("Ренар и юноша", snap, names=True, relations=True, original=source)
    assert [r["kind"] for r in alias["trace"]["names"]] == ["confirmed_alias", "description"]


def test_local_source_is_not_an_id() -> None:
    snap, source = sample()
    result = identity_search("Артур", snap, names=True, relations=True, original=source)
    first = result["entities"][0]
    assert first["local_ref"].startswith("local:") and first["chapters"] == [0]
    assert "Артур" not in result["trace"]["graph_hints"]["entity_names"]
    assert "Локальная подсказка" in graph_context("Артур", [first], snap)["entities_text"]


def test_shuffle_and_conflict() -> None:
    snap, source = sample()
    snap["relations_merged"][2]["direction_conflict"] = True
    outputs = []
    for _ in range(2):
        result = identity_search("Валентин спас Дарину утром", snap,
                                 names=True, relations=True, original=source)
        assert result["trace"]["relations"][0]["reason"]["check_source"]
        outputs.append(result["graph"]["relations"][0])
        for rows in snap.values():
            rows.reverse()
    assert outputs[0] == outputs[1]
