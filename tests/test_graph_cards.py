"""Graph rendering is offline, deterministic and shared by live and replay."""
import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

with patch.dict(os.environ, {
    "OPENAI_API_KEY": "offline-test",
    "DEEPSEEK_API_KEY": "offline-test",
    "FORCE_RELOAD": "False",
    "USE_FAISS": "False",
    "ES_PICKLE_DOCUMENTS_PATH": "",
}):
    from src.agent.agent_graph.agent_graph import app
    from src.config import settings
    from src.utils.snapshot_source import snapshot_mode
    from src.agent.prompts import answer_agent, retrieve_agent
    from src.agent.prompts import retrieve_prompt as retrieval
    from src.agent.services.graph_cards import graph_context
    from src.utils import chapter_search, graph_search


@pytest.fixture
def book() -> dict[str, Any]:
    actors = [
        {
            "entity_id": "id-alfa", "main_name": "Альда", "alt_names": ["Альди"],
            "chapter_ids": [1, 2, 34],
            "actions_by_chapter": [
                {"chapter_id": 1, "summary": "Альда осматривает берег."},
                {"chapter_id": 2, "summary": "Альда идёт в порт."},
                {"chapter_id": 34, "summary": "Пишет письмо. " * 50 + "Спасает Лиру."},
            ],
        },
        {
            "entity_id": "id-beta", "main_name": "Альда", "alt_names": [],
            "chapter_ids": [3], "actions_by_chapter": [],
        },
        {
            "entity_id": "id-gamma", "main_name": "Лира", "alt_names": [],
            "chapter_ids": [34], "actions_by_chapter": [],
            "profile_summary": "Хозяйка таверны.",
        },
    ]
    edges = [{
        "relation_id": "r17", "source_entity": "Альда", "target_entity": "Лира",
        "chapter_id": 34, "source_id": 34,
        "type": "СПАСАЕТ", "description": "Лира спасает Альду.",
    }]
    return {
        "entities_merged": actors,
        "relations_merged": edges,
        "chapters": [
            {"chapter_id": n, "text": "Отрывок " + str(n)} for n in (1, 2, 3, 34)
        ],
        "entity_chapter_index": [
            {
                "entity_id": a["entity_id"], "main_name": a["main_name"],
                "aliases": a["alt_names"], "chapters": a["chapter_ids"],
            }
            for a in actors
        ],
    }


def test_live_replay_and_rendered_model_message(
    book: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(graph_search, "_load_snapshot_indexes", lambda _: book)
    monkeypatch.setattr(chapter_search, "load_snapshot", lambda _: book)
    monkeypatch.setattr(retrieval, "load_snapshot", lambda _: book)
    question = "Лира и Альда. Альди спасает Лиру?"
    hints = {"chapter_ids": [34]}
    saved = deepcopy(book)
    first = retrieve_agent.tool_deterministic_entity_search(question, hints)
    second = retrieve_agent.tool_deterministic_graph_expand(question, hints)
    for result in (first, second):
        selected = deepcopy(result["selected_items"])
        replay = graph_context(question, selected, book, hints=hints)
        for key in ("entities_text", "relations_text"):
            assert result["context"][key] == replay[key]
        assert selected == result["selected_items"]
        text = replay["entities_text"]
        assert "Спасает Лиру" in text
        assert "Блок 34 · обрезано" in text
        assert "Нет описания" in text
        assert "Альди" in text and "не проверены" in text
    assert book == saved
    assert "Хозяйка таверны" in second["context"]["entities_text"]
    inputs = answer_agent.make_user_prompt(
        question, [], [{first["tool_name"]: first["context"]["entities_text"]}]
    )
    outbound = answer_agent.prompt_template.invoke(inputs).to_messages()[-1].content
    assert "id-alfa" in outbound and "id-beta" in outbound and "Спасает Лиру" in outbound


def test_unbound_endpoint_is_not_assigned_by_name_or_source(book: dict[str, Any]) -> None:
    selected = {"relations": [{"relation_id": "r17"}]}
    text = graph_context("Что?", selected, book)["relations_text"]
    assert "Альда (без ID, неоднозначно" in text and "ID сущности 34" not in text
    assert "r17" in text and "Блок 34" in text and "->" not in text
    assert "Лира спасает Альду" in text and "расхождение" in text
    assert "СПАСАЕТ" in text


def test_explicit_id_and_conflicts(book: dict[str, Any]) -> None:
    edge = book["relations_merged"][0]
    edge.update(source_entity_id="id-alfa", target_entity_id="id-gamma",
                metadata={"conflict_flags": ["roles"]})
    text = graph_context("Кто?", {"relations": [edge]}, book)["relations_text"]
    assert "id-alfa" in text and "id-gamma" in text
    assert "id-beta" not in text
    assert "конфликт" in text


def test_no_graph_id_name_only_and_unresolved_id(book: dict[str, Any]) -> None:
    selected = [
        {"main_name": "Альда", "chapters": [11]},
        {"entity_id": "orphan", "chapters": [3]},
        {"actions_by_chapter": [{"summary": "Прошла.", "evidence_refs": [{"source_id": 0}]}]},
    ]
    text = graph_context("Кто?", selected, book)["entities_text"]
    assert "Альда" in text and "ID сущности не указан" in text
    assert "Блок 0" in text and "Прошла." in text
    assert "Без имени" in text and "orphan" in text
    assert "Спасает" not in text and "id-alfa" not in text


def test_participants_and_block_priority(book: dict[str, Any]) -> None:
    selected = [{"entity_id": "id-alfa", "main_name": "Альда"}]
    text = graph_context(
        "Что случилось?", selected, book, hints={"chapter_ids": [2], "entity_names": ["Лира"]},
    )["entities_text"]
    assert "Блок 34" in text and "Спасает Лиру" in text
    assert "Блок 2" in text and "осматривает берег" not in text


def test_replay_does_not_read_old_answer_or_scores(book: dict[str, Any]) -> None:
    selected = [{"entity_id": "id-alfa", "main_name": "Альда",
                 "fact": "PRIVATE", "answer": "PRIVATE", "summary": "PRIVATE"}]
    assert "PRIVATE" not in str(graph_context("Кто?", selected, book))


def test_unrelated_aliases_omitted(book: dict[str, Any]) -> None:
    book["entities_merged"][0]["alt_names"] += ["Морская звезда", "Полярная звезда"]
    selected = [{"entity_id": "id-alfa", "main_name": "Альда"}]
    text = graph_context(
        "Что случилось с Альди?", selected, book, hints={"entity_name_tokens": ["морская"]},
    )["entities_text"]
    assert "Альди" in text and "Морская звезда" in text
    assert "Полярная звезда" not in text and "опущено · 1" in text


def _write_snapshot(base: Path, book: dict[str, Any]) -> None:
    for key, records in book.items():
        (base / f"{key}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
            encoding="utf-8",
        )


def test_local_participant_survives_to_model(
    tmp_path: Path, book: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    book["chapters"].append({"chapter_id": 0, "text": "Альда принесла цветок."})
    book["entity_chapter_index"].append({
        "main_name": "Альда", "chapters": [0], "summary": "Нашла цветок.",
    })
    book["entities_merged"].append({
        "entity_id": None, "main_name": "Альда",
        "actions_by_chapter": [{"source_id": 0, "summary": "Принесла цветок."}],
    })
    _write_snapshot(tmp_path, book)
    monkeypatch.setattr(settings, "SNAPSHOT_DIR", str(tmp_path))
    assert snapshot_mode() == "full"
    monkeypatch.setattr(retrieval, "high_recall_search", lambda **kw: {"documents": []})
    chapters = {row["chapter_id"]: row["text"] for row in book["chapters"]}
    monkeypatch.setattr(
        retrieval.ChapterRetriever, "get_guided_chapters",
        lambda self, hint_chapter_ids, **kw: {
            "chapters": {cid: chapters[cid] for cid in hint_chapter_ids}
        },
    )
    invoke = Mock(return_value={"final_answer": "Ответ.", "has_evidence": True})
    monkeypatch.setattr(answer_agent, "invoke", invoke)
    state = app.invoke({"user_question": "Что сделала Альда?"})
    assert state["snapshot_mode"] == "full"
    inputs = answer_agent.make_user_prompt(**invoke.call_args.kwargs)
    outbound = answer_agent.prompt_template.invoke(inputs).to_messages()[-1].content
    assert "id-alfa" in outbound and "id-beta" in outbound
    assert "Нашла цветок." in outbound and "Принесла цветок." in outbound
    assert "Локальная подсказка Альда · ID сущности не указан" in outbound
    assert "Блок 0 · целиком" in outbound and "Блоки графа · 0" in outbound
    for obs in state["observations"]:
        if obs["tool_name"] in ("deterministic_entity_search", "deterministic_graph_expand"):
            assert obs["hints"]["entity_names"].count("Альда") == 2
            assert all(obs["hints"]["entity_ids"])
    local_only = retrieve_agent.tool_deterministic_graph_expand("цветок")
    assert not local_only["selected_items"]["relations"]
    assert not local_only["hints"]["entity_names"]
    assert not local_only["hints"]["entity_ids"]
    assert "id-alfa" not in local_only["context"]["entities_text"]


@pytest.mark.parametrize("broken", [
    {}, {"main_name": "Путник"}, {"chapters": [1]},
    {"main_name": "Путник", "chapter_ids": [77]},
    {"main_name": "Путник", "chapter_id": 1, "source_id": 2},
])
def test_corrupt_local_rows_do_not_enable_graph(
    tmp_path: Path, book: dict[str, Any], broken: dict[str, Any],
) -> None:
    book["entities_merged"].append(broken)
    _write_snapshot(tmp_path, book)
    assert snapshot_mode(str(tmp_path)) == "text_only"


@pytest.mark.parametrize("key", ["entities_merged", "entity_chapter_index"])
def test_no_identified_participants(
    tmp_path: Path, book: dict[str, Any], key: str,
) -> None:
    book[key] = [{"main_name": "Путник", "chapters": [1]}]
    _write_snapshot(tmp_path, book)
    assert snapshot_mode(str(tmp_path)) == "text_only"


def test_old_summary_without_merged_record(book: dict[str, Any]) -> None:
    selected = [{"entity_id": "unmatched", "main_name": "Альда", "summary": "Вышла в море."}]
    card = graph_context("Что?", selected, book)["entities_text"]
    assert "Вышла в море." in card and "id-alfa" not in card
