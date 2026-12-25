"""Exercise the compiled agent without a paid model or an external index."""
import os
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
from langchain_core.documents import Document

with patch.dict(os.environ, {
    "OPENAI_API_KEY": "offline-test",
    "DEEPSEEK_API_KEY": "offline-test",
    "FORCE_RELOAD": "False",
    "USE_FAISS": "False",
    "ES_PICKLE_DOCUMENTS_PATH": "",
}):
    from src.agent.agent_graph.agent_graph import app
    from src.agent.agent_graph.nodes import agent_nodes as nodes
    from src.agent.prompts import retrieve_prompt as retrieval
    from src.agent.services.text_search import query_words, search_chapters
    from src.agent.vector_store.chapter_retriever import ChapterRetriever
    from src.agent.vector_store.retriever import OpenSearchStore


@pytest.fixture
def generator(monkeypatch: pytest.MonkeyPatch) -> Mock:
    invoke = Mock(return_value={
        "final_answer": "Ответ на основе источников.", "has_evidence": True,
    })
    monkeypatch.setattr(nodes.answer_agent, "invoke", invoke)
    monkeypatch.setattr(nodes, "snapshot_mode", lambda: "full")
    monkeypatch.setattr(nodes.settings, "MAX_CHAPTERS_IN_CONTEXT", 3)
    return invoke


@pytest.mark.parametrize("left,right", [(0, 900), (800, 900), (900, 0), (0, 0)])
def test_window(left: int, right: int) -> None:
    text = " " * left + "Щит" + " " * right
    hit, = search_chapters([{"chapter_id": 0, "text": text}], ["щит"], 1)
    assert hit["snippet"] == text[hit["start"]:hit["end"]]
    assert len(hit["snippet"]) <= 600
    assert "Щит" in hit["snippet"]
    assert hit["matched_keywords"] == ["щит"]


def test_window_prefers_close_pair_and_marks_titles() -> None:
    text = "Щит и ворота." + " " * 900 + "Щит и меч."
    hits = search_chapters([
        {"chapter_id": 8, "text": text},
        {"chapter_id": 11, "title": "Меч", "text": "Поле"},
    ], ["щит", "меч"], 2)
    assert "Щит и меч" in hits[0]["snippet"]
    assert hits[1]["field"] == "title"
    assert hits[1]["snippet"] == "Меч"


@pytest.mark.parametrize("query", ["Кто такие Зорин и Веста?", "Как Веста узнала Зорина?"])
def test_query_order_case_and_rare_cooccurrence(query: str) -> None:
    chapters = [
        {"chapter_id": 1, "text": "Зорин " * 4},
        {"chapter_id": 2, "text": "Веста видела Зорина."},
        {"chapter_id": 3, "text": "Зорин смотрел в окно."},
    ]
    hits = search_chapters(chapters, query_words(query), 3)
    assert hits[0]["chapter_id"] == 2
    assert query_words("Кто такой страж?") == ["страж"]
    assert query_words("Где случился пожар?") == ["случился", "пожар"]


def test_mixed_index_edition_and_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    docs = [
        Document(page_content=text, metadata={"source": "book", "source_id": cid})
        for cid, text in [(31, "passage: �синий"), (7, "чужая книга"), (4, "лист")]
    ]
    chapters = [
        {"chapter_id": 31, "text": "Виден синий цвет"},
        {"chapter_id": 7, "text": "крыша"},
        {"chapter_id": 4, "text": "лист"},
    ]
    monkeypatch.setattr(retrieval, "load_snapshot", lambda _: {"chapters": chapters})
    monkeypatch.setattr(retrieval, "high_recall_search", lambda **kw: {"documents": docs})
    result = nodes.retrieve_agent.tool_semantic_search("цвет")
    assert result["hints"]["chapter_ids"] == [31, 4]
    assert len(result["rejected_items"]) == 1
    assert not result["error"]
    assert "чужая книга" not in str(result["context"])
    assert result["source_fragments"][0]["snippet"] == "синий"


@pytest.mark.parametrize("answer", [None, " ", {}, {"final_answer": None}, {"final_answer": []}])
def test_bad_generator_output(answer: Any, generator: Mock) -> None:
    generator.return_value = answer
    result = nodes.final_answer_node({"user_question": "Что?", "context": [{"text": "Гора."}]})
    assert result["answer_status"] == "error"
    assert "Не удалось" in result["final_answer"]


def test_unavailable_semantic_backends() -> None:
    store = OpenSearchStore.__new__(OpenSearchStore)
    store._retriever = Mock()
    store._retriever.invoke.side_effect = TimeoutError()
    store._vector_store = Mock()
    store._vector_store.similarity_search.side_effect = TimeoutError()
    result = store.high_recall_search("Где?")
    assert not result["documents"]
    assert result["error"]


def test_mget_partial_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    reader = ChapterRetriever()
    client = Mock()
    client.mget.return_value = {"docs": [
        {"_id": "8", "found": True, "_source": {"chapter_text": "Текст"}},
        {"_id": "9", "found": False},
        {"_id": "4", "error": "failed"},
    ]}
    monkeypatch.setattr(reader, "_setup_opensearch_client", lambda: client)
    result = reader.get_guided_chapters([8, 9, 4, 0])
    assert result["selected_items"] == [8]
    assert result["failed_ids"] == [0, 4]
    assert result["rejected_items"] == [0, 4, 9]
    client.mget.side_effect = TimeoutError()
    assert reader.get_guided_chapters([2])["failed_ids"] == [2]


@pytest.mark.parametrize("mode,status", [
    ("empty", "no_evidence"), ("failure", "error"), ("partial", "partial"),
    ("generation_failure", "error"), ("healthy", "ok"),
])
def test_compiled_result_status(
    monkeypatch: pytest.MonkeyPatch, generator: Mock, mode: str, status: str
) -> None:
    def run_tool(tool_name: str, **kwargs: Any) -> dict[str, Any]:
        if mode in {"failure", "partial"} and tool_name == "semantic_search":
            raise TimeoutError("PRIVATE")
        if mode not in {"failure", "empty"} and tool_name == "fulltext_keyword_search":
            return {"context": {"chapters_text": "Страж открыл дверь."}}
        return {}

    if mode == "generation_failure":
        generator.side_effect = ValueError("PRIVATE")
    monkeypatch.setattr(nodes.retrieve_agent, "run_tool", run_tool)
    state = app.invoke({"user_question": "Что произошло?"})
    assert state["answer_status"] == status
    assert "PRIVATE" not in state["final_answer"]
    assert generator.call_count == int(mode not in {"failure", "empty"})


@pytest.mark.parametrize("initial,budget,broken", [
    (False, 3, False), (True, 3, False), (True, 2, False), (True, 3, True),
])
def test_read_new_relation_only_once(
    monkeypatch: pytest.MonkeyPatch, generator: Mock,
    initial: bool, budget: int, broken: bool,
) -> None:
    reads = []

    def run_tool(tool_name: str, **kwargs: Any) -> dict[str, Any]:
        if initial and tool_name == "semantic_search":
            return {"hints": {"chapter_ids": [99]}}
        if initial and tool_name == "fulltext_keyword_search":
            return {"hints": {"chapter_ids": list(range(20))}}
        if tool_name == "deterministic_graph_expand":
            return {
                "selected_items": {
                    "relations": [{"chapter_id": 45}, {"chapter_id": 45}],
                    "entities": [], "chapters": [],
                },
                "hints": {"chapter_ids": list(range(5)) if initial else []},
            }
        if tool_name == "chapter_fetch":
            ids = kwargs["chapter_ids"]
            reads.append(ids)
            if broken and 45 in ids:
                raise TimeoutError()
            return {
                "context": {"chapters_text": " ".join(f"doc-{i}" for i in ids)},
                "selected_items": [{"chapter_id": i} for i in ids],
            }
        return {}

    monkeypatch.setattr(nodes.retrieve_agent, "run_tool", run_tool)
    state = app.invoke({"user_question": "Кто?", "react_max_iterations": budget})
    expected = [[0, 99] + list(range(1, 11))] if initial else []
    if budget >= 3:
        expected.append([45])
    assert reads == expected
    assert state["requested_chapter_ids"] == sum(expected, [])
    assert state["missing_chapter_ids"] == ([45] if broken else [])
    assert (45 in state["read_chapter_ids"]) == (not broken and budget >= 3)
    assert ("doc-45" in str(generator.call_args.kwargs["context"])) == (not broken and budget >= 3)
    assert state["tool_calls"][0]["input"]["hints"]["chapter_ids"] == []
    assert state["observations"][0]["input"]["hints"]["chapter_ids"] == []
    graph = next(e for e in state["evidence"] if e["tool_name"] == "deterministic_graph_expand")
    assert graph["selected_count"] == 2
    assert graph["selected_counts"]["relations"] == 2
    assert state["answer_status"] == ("partial" if broken else "ok")


def test_text_only_through_streamlit(
    monkeypatch: pytest.MonkeyPatch, generator: Mock
) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(nodes, "snapshot_mode", lambda: "text_only")
    chapters = [{"chapter_id": 14, "text": "Дождь. " * 180 + "Мост рухнул."}]
    monkeypatch.setattr(retrieval, "load_snapshot", lambda _: {"chapters": chapters})
    monkeypatch.setattr(retrieval, "high_recall_search", Mock(side_effect=AssertionError))
    ui = AppTest.from_file(str(Path(__file__).parents[1] / "app.py")).run()
    ui.text_area[0].set_value("Как рухнул мост?")
    next(button for button in ui.button if "ответ" in button.label).click().run()
    assert not ui.exception
    entry = ui.session_state["history"][-1]
    assert entry["answer_status"] == "partial"
    assert ui.warning and "только на тексте" in ui.warning[0].value
    assert any("Блок 14" in label.value for label in ui.caption)
    hit = entry["source_fragments"][0]
    assert hit["snippet"] == chapters[0]["text"][hit["start"]:hit["end"]]
    assert "Мост рухнул" in hit["snippet"]
    assert ui.text[0].value == hit["snippet"].strip()
    assert "Мост рухнул" in str(generator.call_args.kwargs["context"])
    retrieval.high_recall_search.assert_not_called()


def test_followup_respects_batch_limit(
    monkeypatch: pytest.MonkeyPatch, generator: Mock
) -> None:
    def run_tool(tool_name: str, **kwargs: Any) -> dict[str, Any]:
        if tool_name == "fulltext_keyword_search":
            return {"hints": {"chapter_ids": [22]}}
        if tool_name == "deterministic_graph_expand":
            return {"hints": {"chapter_ids": [22] + list(range(90, 150))}}
        if tool_name == "chapter_fetch":
            ids = kwargs["chapter_ids"]
            return {
                "context": {"chapters_text": " ".join(f"doc-{i}" for i in ids)},
                "selected_items": [{"chapter_id": i} for i in ids],
            }
        return {}

    monkeypatch.setattr(nodes.retrieve_agent, "run_tool", run_tool)
    state = app.invoke({"user_question": "Кто?"})
    assert state["read_chapter_ids"] == [22, 90, 91, 92]
    assert state["requested_chapter_ids"] == state["read_chapter_ids"]
    assert state["react_iteration"] == 3
    assert generator.call_count == 1


@pytest.mark.parametrize("enabled,summaries", [(True, True), (False, True), (True, False)])
def test_scene20_live_graph_and_fallback(
    monkeypatch: pytest.MonkeyPatch, generator: Mock, enabled: bool, summaries: bool,
) -> None:
    book = {i: f"Запись {i}" for i in range(32)}
    data = {"chapters": [{"chapter_id": i, "text": t} for i, t in book.items()]}
    if summaries:
        data["chapter_summaries"] = [
            {"chapter_id": i, "summary": "Пожар маяка" if i == 30 else "Дорога"}
            for i in book
        ]
    monkeypatch.setattr(nodes, "snapshot", lambda: ("full", data))
    monkeypatch.setattr(nodes.settings, "SCENE20_ENABLED", enabled)
    calls: list[list[int]] = []

    def run_tool(tool_name: str, **kwargs: Any) -> dict[str, Any]:
        if tool_name == "semantic_search":
            return {"hints": {"chapter_ids": [1, 3, 5, 7, 9, 11]}}
        if tool_name == "fulltext_keyword_search":
            return {"hints": {"chapter_ids": list(range(0, 27, 2))}}
        if tool_name == "chapter_fetch":
            ids = kwargs["chapter_ids"]
            calls.append(ids)
            assert kwargs["max_chapters"] == len(ids)
            return {
                "selected_items": [{"chapter_id": i, "snippet": book[i]} for i in ids],
                "context": {"chapters_text": "\n".join(book[i] for i in ids)},
            }
        if tool_name == "deterministic_entity_search":
            return {"selected_items": [{"chapters": [30, 30]}],
                    "context": {"entities_text": "Карточка смотрителя"}}
        if tool_name == "deterministic_graph_expand":
            return {"selected_items": {
                "relations": [{"chapter_id": i} for i in [3, 27, 28, 29, 30]],
                "chapters": [{"chapter_id": 3, "snippet": book[3]}],
            }, "context": {"relations_text": "Свидетели пожара"}}
        return {}

    monkeypatch.setattr(nodes.retrieve_agent, "run_tool", run_tool)
    state = app.invoke({"user_question": "Где произошёл пожар маяка?"})
    first, second = calls
    assert first == list(range(12))
    assert state["read_chapter_ids"] == first + second
    assert len(set(first + second)) == len(first + second)
    context = str(generator.call_args.kwargs["context"])
    assert "Карточка смотрителя" in context and "Свидетели пожара" in context
    if enabled and summaries:
        assert state["reading_policy"] == "Scene20"
        assert len(second) == 8 and second[0] == 30
        assert book[30] in context
    else:
        assert state["reading_policy"] == "graph"
        assert second == [27, 28, 29]
    assert generator.call_count == 1


@pytest.mark.parametrize("enabled", [True, False])
def test_scene20_vector_profile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, enabled: bool,
) -> None:
    store = OpenSearchStore.__new__(OpenSearchStore)
    store._vector_store = Mock()
    path = tmp_path / "legacy.pkl"
    path.touch()
    monkeypatch.setattr(nodes.settings, "ES_PICKLE_DOCUMENTS_PATH", str(path))
    monkeypatch.setattr(nodes.settings, "SCENE20_ENABLED", enabled)
    monkeypatch.setattr(nodes.settings, "PHASE_A_RECALL_K", 20)
    monkeypatch.setattr(nodes.settings, "ES_RETRIEVER_K", 50)
    with patch("src.agent.vector_store.retriever.pickle.load", return_value=[]) as load:
        store._setup_retriever()
    assert load.call_count == int(not enabled)
    params = store._vector_store.as_retriever.call_args.kwargs
    assert params["search_kwargs"]["k"] == (20 if enabled else 50)


def test_model_reports_insufficient_evidence(generator: Mock) -> None:
    generator.return_value = {"final_answer": "Подтверждения нет.", "has_evidence": False}
    state = nodes.final_answer_node({"user_question": "Когда?", "context": [{"text": "Поле."}]})
    assert state["answer_status"] == "no_evidence"


def test_unavailable_snapshot(
    monkeypatch: pytest.MonkeyPatch, generator: Mock
) -> None:
    monkeypatch.setattr(nodes, "snapshot_mode", lambda: "unavailable")
    tool = Mock(side_effect=AssertionError)
    monkeypatch.setattr(nodes.retrieve_agent, "run_tool", tool)
    state = app.invoke({"user_question": "Кто?"})
    tool.assert_not_called()
    generator.assert_not_called()
    assert state["answer_status"] == "error"
    assert state["failed_tools"] == ["snapshot"]


def test_unavailable_retriever(monkeypatch: pytest.MonkeyPatch) -> None:
    from importlib import import_module

    module = import_module("src.agent.vector_store.retriever")
    monkeypatch.setattr(module, "elastic_store", None)
    monkeypatch.setattr(module, "retriever", None)
    result = module.high_recall_search("Почему?")
    assert result["documents"] == []
    assert result["error"]


def test_chapter_version_mismatch_is_not_read(
    monkeypatch: pytest.MonkeyPatch, generator: Mock
) -> None:
    chapters = [{"chapter_id": 14, "text": "Берег."}, {"chapter_id": 8, "text": "Лодка."}]
    monkeypatch.setattr(retrieval, "load_snapshot", lambda _: {"chapters": chapters})
    client = Mock()
    client.mget.return_value = {"docs": [
        {"_id": "14", "found": True, "_source": {"chapter_text": "Маяк."}},
        {"_id": "8", "found": True, "_source": {"chapter_text": "Лодка."}},
    ]}
    monkeypatch.setattr(ChapterRetriever, "_setup_opensearch_client", lambda self: client)
    result = nodes.retrieve_agent.tool_chapter_fetch([14, 8])
    assert result["failed_ids"] == [14]
    assert result["hints"]["chapter_ids"] == [8]
    assert "Маяк" not in result["context"]["chapters_text"]
    assert "Лодка" in result["context"]["chapters_text"]


def test_streamlit_catches_request_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(app, "invoke", Mock(side_effect=TimeoutError("PRIVATE")))
    ui = AppTest.from_file(str(Path(__file__).parents[1] / "app.py")).run()
    ui.text_area[0].set_value("Что случилось?")
    next(button for button in ui.button if "ответ" in button.label).click().run()
    assert not ui.exception
    entry = ui.session_state["history"][-1]
    assert entry["answer_status"] == "error"
    assert "PRIVATE" not in entry["answer"]
    assert ui.error[0].value == entry["answer"]


@pytest.mark.parametrize("second_bad", [True, False])
def test_one_answer_format_retry(generator: Mock, second_bad: bool) -> None:
    malformed = nodes.AnswerFormatError("Invalid JSON")
    generator.side_effect = [
        malformed,
        malformed if second_bad else {"has_evidence": True, "final_answer": "Заря"},
    ]
    state = nodes.final_answer_node({
        "user_question": "Что наступило?", "context": [{"text": "Заря"}],
    })
    assert generator.call_count == 2
    assert generator.call_args_list[0] == generator.call_args_list[1]
    assert state["answer_status"] == ("error" if second_bad else "ok")
