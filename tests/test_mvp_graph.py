"""Offline merge, batch integrity and source provenance regressions."""
import asyncio
import json
import pickle
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from tools.preprocess_book.make_graph.v2_llm_judge import LLMJudge
from tools.preprocess_book.make_graph.v2_models import (
    CandidateScore, EntityCluster, RepairCandidate,
)
from tools.preprocess_book.make_graph.v2_verification_pipeline import VerificationPipelineV2


def pipeline(tmp_path: Path) -> VerificationPipelineV2:
    return VerificationPipelineV2(
        tmp_path, tmp_path / "graph.pkl", tmp_path / "trace.jsonl",
        llm_enabled=False, enable_bridge_merge=False,
    )


def node(sid: int) -> dict[str, Any]:
    return dict(
        main_name="Василий", classification="персонаж", alt_names=[],
        actions=[{"description": "Пишет", "source_id": sid, "chapter_id": sid}],
    )


def batch(tmp_path: Path, sid: int, nodes: list[dict[str, Any]]) -> None:
    base = tmp_path / "_batch_payloads"
    base.mkdir(exist_ok=True)
    (base / f"batch_{sid:03d}_{sid}_{sid}.json").write_text(
        json.dumps({"nodes": nodes, "relations": []}), encoding="utf-8"
    )


@pytest.mark.parametrize("payload,status", [
    ({"is_same_entity": True}, "accepted"),
    ({"is_same_entity": False}, "different"),
    ({"is_same_entity": "false"}, "invalid"),
    ({"is_same_entity": "no"}, "invalid"),
    ({"is_same_entity": "true"}, "invalid"),
    ({"is_same_entity": 1}, "invalid"),
    ({"is_same_entity": None}, "invalid"),
    ({}, "invalid"),
    (True, "invalid"),
    ({"is_same_entity": True, "hard_conflict_flags": ["family"]}, "blocked"),
    ({"is_same_entity": True, "merge_blocked_by": "ambiguous"}, "blocked"),
])
def test_judge_merge_and_repair(tmp_path: Path, payload: Any, status: str) -> None:
    normalized = LLMJudge._normalize_payload(payload)
    assert normalized["is_same_entity"] is (status == "accepted")
    pipe = pipeline(tmp_path)
    clusters = {
        key: EntityCluster(key, "Василий", "персонаж") for key in ["a", "b"]
    }
    pipe.cluster_manager.clusters = clusters
    pipe.judge.verify_async = AsyncMock(return_value=payload)
    event = pipe._build_event((1,), 1, node(1))
    checked = asyncio.run(pipe._judge_candidate_async(
        event, CandidateScore("a", 1, 1, 1, 1), clusters["a"]
    ))
    retry = asyncio.run(pipe._judge_repair_candidate_async(
        1, RepairCandidate("a", "b", 1, 1, 1, 1, 1)
    ))
    for result in checked, retry:
        assert result["is_same"] is (status == "accepted")
        assert result["judge"]["decision_status"] == status


@pytest.mark.parametrize("accept_first", [True, False])
def test_actual_judge_history(tmp_path: Path, accept_first: bool) -> None:
    batch(tmp_path, 0, [node(0) for _ in range(5)])
    batch(tmp_path, 1, [node(1)])
    pipe = pipeline(tmp_path)
    responses = [accept_first, False, True, False, True]
    judge = AsyncMock(side_effect=[{"is_same_entity": v} for v in responses])
    pipe.judge.verify_async = judge
    asyncio.run(pipe.run_async())
    trace = [
        r for r in map(json.loads, pipe.logs_path.read_text(encoding="utf-8").splitlines())
        if r["stage"] == "per_event"
    ][-1]
    checked = [row["cluster_id"] for row in trace["candidates_checked"]]
    assert len(checked) == judge.await_count == (1 if accept_first else 5)
    assert len(trace["proposed_cluster_ids"]) == 5
    assert trace["checked_cluster_ids"] == checked
    assert trace["eligible_cluster_ids"] == [cid for cid, v in zip(checked, responses) if v]
    assert trace["selected_cluster_id"] == trace["assigned_cluster_id"]
    assert trace["selected_cluster_id"] in trace["eligible_cluster_ids"]
    assert trace["stop_reason"] == ("first_accepted" if accept_first else "all_checked")


def test_verified_mentions_survive_readback_and_slice(tmp_path: Path) -> None:
    from tools.preprocess_book.make_graph.v2_io import load_results
    from tools.preprocess_book.snapshot.exporter import _extract_merged_entities_and_relations

    nodes = [
        dict(node(0), actions=[], source_id=0),
        dict(node(0), actions=[], source_id=1),
        dict(node(0), actions=[], main_name="Изолированный"),
        dict(node(0), actions=[], main_name="Свидетель", mention_source_ids=[0]),
    ]
    root = tmp_path / "_batch_payloads"
    root.mkdir()
    (root / "batch_000_0_1.json").write_text(json.dumps({
        "nodes": nodes,
        "relations": [{
            "source_node_id": "Василий", "target_node_id": "Свидетель",
            "source_node_type": "персонаж", "target_node_type": "персонаж",
            "type": "Знают", "descriptions": [node(0)["actions"][0]],
        }],
    }), encoding="utf-8")
    sliced, = load_results(tmp_path, max_files=1)
    assert [n["main_name"] for n in sliced["nodes"]] == ["Василий", "Свидетель"]
    pipe = pipeline(tmp_path)
    asyncio.run(pipe.run_async())
    graph = pickle.loads(pipe.output_path.read_bytes())
    records = list(graph.nodes.nodes.values())
    assert len(records) == 4
    assert not any(n.actions for n in records)
    assert sorted(n.mention_source_ids for n in records) == [[], [0], [0], [1]]
    assert "unresolved" in pipe.logs_path.read_text(encoding="utf-8")
    entities, _, index = _extract_merged_entities_and_relations(pipe.output_path)
    assert sorted(i.chapters for i in index) == [[], [0], [0], [1]]
    assert all(not e.actions_by_chapter for e in entities)


def test_mentions_survive_chunk_clean(tmp_path: Path) -> None:
    from tools.preprocess_book.make_graph.extraction_service import ExtractionService

    service = ExtractionService(object(), object(), results_dir=tmp_path)
    service._invoke_extraction_for_batch_impl = AsyncMock(return_value={
        "nodes": [dict(node(3), actions=[])], "relations": [],
    })
    result = asyncio.run(service._invoke_extraction_for_batch(
        [2, 3], [{"source_id": 3, "text": "Василий."}]
    ))
    clean = service._normalize_result(result, (2, 3))
    assert clean["nodes"][0]["mention_source_ids"] == [3]
    assert not clean["nodes"][0]["actions"]


def test_empty_legacy_action_has_no_first_chapter(tmp_path: Path) -> None:
    pipe = pipeline(tmp_path)
    event = pipe._build_event((6, 9), 3, dict(node(6), actions=[]))
    cluster = pipe.cluster_manager.create_cluster(event)
    assert not pipe.cluster_manager.clusters[cluster].actions
    assert event.chapter_id is None


@pytest.mark.parametrize("text", [
    '{"is_same_entity":true, "merge_blocked_by":',
    '{"is_same_entity":true, "hard_conflict_flags":[',
    '{"is_same_entity":false,"is_same_entity":true}',
    '{"is_same_entity":true} garbage',
])
def test_raw_verdict_rejects_partial_or_duplicate_keys(text: str) -> None:
    from langchain_core.output_parsers import JsonOutputParser
    from langchain_core.runnables import RunnableLambda
    from tools.preprocess_book.prompts.verificator import Verification

    agent = Verification(llm=RunnableLambda(lambda _: text), parser=JsonOutputParser())
    with pytest.raises(ValueError):
        agent.make_llm_chain().invoke({"messages": []})


@pytest.mark.parametrize("enabled", [True, False])
def test_judge_attempts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    batch(tmp_path, 0, [node(0)])
    batch(tmp_path, 1, [node(1)])
    pipe = pipeline(tmp_path)
    pipe.judge.enabled = enabled
    pipe.judge._invoke_once = Mock(side_effect=[
        TimeoutError("timeout"), {"is_same_entity": True},
    ])
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    asyncio.run(pipe.run_async())
    trace = [
        r for r in map(json.loads, pipe.logs_path.read_text(encoding="utf-8").splitlines())
        if r["stage"] == "per_event"
    ][-1]
    assert trace["judge_attempts"] == pipe.judge._invoke_once.call_count == (2 if enabled else 0)
    assert len(trace["checked_cluster_ids"]) == int(enabled)


def test_legacy_relation_only(tmp_path: Path) -> None:
    from src.utils.graph_search import (
        AllBookNodes, AllBooksEdges, BookEdges, BookGraph, BookNode, Description,
    )
    from tools.preprocess_book.snapshot.exporter import _extract_merged_entities_and_relations

    actors = {name: BookNode(name, "персонаж") for name in ("Страж", "Гость")}
    for actor in actors.values():
        if hasattr(actor, "mention_source_ids"):
            del actor.mention_source_ids
    edge = BookEdges("Гость", "Страж", [Description("Говорят", "Встреча", (7,))])
    graph = BookGraph(AllBookNodes(nodes=actors), AllBooksEdges({("Гость", "Страж"): edge}))
    path = tmp_path / "old.pkl"
    path.write_bytes(pickle.dumps(graph))
    entities, _, index = _extract_merged_entities_and_relations(path)
    assert all(r.chapters == [7] for r in index)
    assert all(not e.actions_by_chapter for e in entities)


@pytest.mark.parametrize("overlap", [0, 250])
@pytest.mark.parametrize("mode", ["empty", "solid", "repeated"])
def test_chunk_coordinates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, overlap: int, mode: str
) -> None:
    from tools.preprocess_book.make_graph import extraction_service as module

    text = {"empty": "", "solid": "Ж" * 8000, "repeated": "Свет в окне. " * 645}[mode]
    monkeypatch.setattr(module, "EXTRACTION_SMALL_CHUNK_SIZE", 4000)
    monkeypatch.setattr(module, "EXTRACTION_SMALL_CHUNK_OVERLAP", overlap)
    service = module.ExtractionService(object(), object(), results_dir=tmp_path)
    chunks = service._build_small_chunk_blocks([{"source_id": 41, "text": text}])
    end = 0
    assert bool(chunks) == bool(text)
    for (row,) in chunks:
        start = row["char_start"]
        assert 0 < len(row["text"]) <= 4000
        assert text[start:row["char_end"]] == row["text"]
        assert end - start <= overlap
        assert not text[end:start].strip()
        if mode == "solid" and end:
            assert end - start == overlap
        assert row["char_end"] > end
        end = row["char_end"]
    assert not text[end:].strip()


@pytest.mark.parametrize("include_empty", [True, False])
@pytest.mark.parametrize("content", ["{", "{}", '{"nodes":[],"relations":"bad"}', None])
def test_bad_batch_never_reuses_old_graph(
    tmp_path: Path, include_empty: bool, content: str | None
) -> None:
    from tools.preprocess_book.make_graph.v2_io import load_results

    root = tmp_path / "_batch_payloads"
    root.mkdir()
    if content is not None:
        (root / "batch_000_0_0.json").write_text(content, encoding="utf-8")
    (tmp_path / "0.pkl").write_bytes(pickle.dumps({"nodes": [node(0)]}))
    with pytest.raises((FileNotFoundError, ValueError)):
        load_results(tmp_path, include_empty=include_empty)


@pytest.mark.parametrize("failure", ["empty", "names", "relations", "broken", "truncated"])
def test_chunk_coverage_and_partial_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from langchain_core.documents import Document
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda
    from tools.preprocess_book.make_graph import extraction_service as module
    from tools.preprocess_book.make_graph.v2_io import load_results
    from tools.preprocess_book.prompts.extract_names import ExtractNames
    from tools.preprocess_book.prompts.extract_relations import ExtractRelations

    monkeypatch.setattr(module, "EXTRACTION_USE_SMALL_CHUNKS", True)
    monkeypatch.setattr(module, "EXTRACTION_SMALL_CHUNK_SIZE", 4000)
    monkeypatch.setattr(module, "EXTRACTION_SMALL_CHUNK_OVERLAP", 0)
    monkeypatch.setenv("PREPROCESS_LLM_TRACE_DIR", str(tmp_path / "traces"))

    def invoke(prompt: Any, step: str) -> AIMessage:
        if "второе окно" in str(prompt):
            if step == failure:
                raise TimeoutError("offline")
            if failure == "broken":
                return AIMessage(content="{}")
            if failure == "truncated" and step == "relations":
                return AIMessage(content='{"relations":[],"next":{"other":true}')
        return AIMessage(content='{"nodes":[],"relations":[]}')

    names = ExtractNames(RunnableLambda(lambda prompt: invoke(prompt, "names")))
    relations = ExtractRelations(RunnableLambda(lambda prompt: invoke(prompt, "relations")))
    service = module.ExtractionService(names, relations, results_dir=tmp_path)
    docs = [Document(page_content="А" * 4000 + " второе окно", metadata={"source_id": 7})]
    if failure == "empty":
        service.extract_from_texts(docs)
        assert load_results(tmp_path, include_empty=True)[0]["nodes"] == []
    else:
        with pytest.raises(RuntimeError, match="Incomplete"):
            service.extract_from_texts(docs)
        with pytest.raises(ValueError):
            load_results(tmp_path)
    coverage = json.loads((tmp_path / "_extraction_coverage.json").read_text(encoding="utf-8"))
    assert len(coverage["expected_chunk_ids"]) == 2
    assert len(coverage["completed_chunk_ids"]) == (2 if failure == "empty" else 1)
    assert coverage["status"] == ("complete" if failure == "empty" else "partial")
    requests = list(tmp_path.glob("traces/extraction/*/*/request.json"))
    assert len(requests) >= 3
    for path in requests:
        request = json.loads(path.read_text(encoding="utf-8"))
        assert request["context"]["chapter_blocks"][0]["chunk_id"] in coverage["expected_chunk_ids"]
        assert request["context"]["run_id"] == coverage["run_id"]
        response = path.with_name("response.json")
        if response.exists():
            raw = json.loads(response.read_text(encoding="utf-8"))
            assert raw["raw_content"] in (
                '{"nodes":[],"relations":[]}', "{}", '{"relations":[],"next":{"other":true}',
            )
            if raw["raw_content"] != '{"nodes":[],"relations":[]}':
                assert path.with_name("parse_error.json").exists()
        else:
            assert path.with_name("error.json").exists()


def test_missing_expected_package(tmp_path: Path) -> None:
    batch(tmp_path, 0, [node(0)])
    batch(tmp_path, 2, [node(2)])
    pipe = pipeline(tmp_path)
    pipe.expected_source_ids = {0, 1, 2}
    with pytest.raises(ValueError, match="missing"):
        asyncio.run(pipe.run_async())
    assert not pipe.output_path.exists()


def test_legacy_single_and_tuple_files(tmp_path: Path) -> None:
    from tools.preprocess_book.make_graph.v2_io import load_results

    legacy = dict(node(0), actions=[])
    (tmp_path / "0.pkl").write_bytes(pickle.dumps({"nodes": [legacy], "relations": []}))
    (tmp_path / "(1, 2).pkl").write_bytes(pickle.dumps({
        "nodes": [legacy, node(1), node(2)], "relations": [],
    }))
    first, second = load_results(tmp_path, max_files=2)
    assert first["nodes"][0]["mention_source_ids"] == [0]
    assert second["_source_id"] == (1,)
    assert second["_unresolved_mentions"] == [{"name": "Василий", "retained": False}]
    assert len(second["nodes"]) == 1
    assert second["nodes"][0]["actions"] == node(1)["actions"]


def test_filter_alias_and_conflicting_chapter(tmp_path: Path) -> None:
    from tools.preprocess_book.make_graph.extraction_service import ExtractionService
    from tools.preprocess_book.make_graph.v2_io import _filter_payload_to_source_ids

    fact = {"source_id": 0, "chapter_id": 1, "description": "Ушёл"}
    relations = [
        {"source_node_id": "Первый", "target_node_id": "Второй",
         "type": "Встреча", "descriptions": node(sid)["actions"]}
        for sid in (0, 1)
    ]
    data = {"relations": relations, "nodes": [
        dict(node(0), actions=[], main_name="Первый", alt_names=["Будущее"]),
        dict(node(0), actions=[fact]),
    ]}
    filtered = _filter_payload_to_source_ids(data, {0})
    assert len(filtered["nodes"]) == 1
    assert not filtered["nodes"][0]["alt_names"]
    service = ExtractionService(object(), object(), results_dir=tmp_path)
    clean = service._enforce_nodes_relations_closure(data, (0, 1))
    second, = [n for n in clean["nodes"] if n["main_name"] == "Второй"]
    assert second["mention_source_ids"] == [0, 1]
    assert not second["actions"]


def test_export_reads_new_batch_before_legacy(tmp_path: Path) -> None:
    from tools.preprocess_book.snapshot.exporter import _extract_raw_from_results

    (tmp_path / "0.pkl").write_bytes(pickle.dumps({
        "nodes": [dict(node(0), main_name="Устаревший")], "relations": [],
    }))
    batch(tmp_path, 0, [node(0), dict(node(0), actions=[], main_name="Участник")])
    batch(tmp_path, 1, [node(1)])
    entities, _, ids = _extract_raw_from_results(tmp_path, max_files=1)
    assert ids == [0]
    assert [e.main_name for e in entities] == ["Василий", "Участник"]
    assert entities[0].actions
    assert not entities[1].actions


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("entry", ["nodes", "relations"])
def test_corrupt_nested_payload(tmp_path: Path, legacy: bool, entry: str) -> None:
    from tools.preprocess_book.make_graph.v2_io import load_results

    data = {"nodes": [], "relations": [], entry: [{}]}
    if legacy:
        (tmp_path / "0.pkl").write_bytes(pickle.dumps(data))
    else:
        directory = tmp_path / "_batch_payloads"
        directory.mkdir()
        (directory / "batch_000_0_0.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_results(tmp_path)


@pytest.mark.parametrize("binding", [
    {"mention_source_ids": [2]}, {"source_id": 2}, {"chapter_id": 2},
    {"source_id": 0, "chapter_id": 1},
])
def test_bad_provenance(tmp_path: Path, binding: dict[str, Any]) -> None:
    from tools.preprocess_book.make_graph.v2_io import load_results

    root = tmp_path / "_batch_payloads"
    root.mkdir()
    raw = {"nodes": [dict(node(0), actions=[], **binding)], "relations": []}
    (root / "batch_000_0_1.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        load_results(tmp_path)


def test_same_extractor_must_produce_both_fields(tmp_path: Path) -> None:
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda
    from tools.preprocess_book.make_graph.extraction_service import ExtractionService
    from tools.preprocess_book.prompts.extract_names import ExtractNames

    class DualExtractor(ExtractNames):
        def make_user_prompt(self, **kwargs: Any) -> dict[str, Any]:
            return {"messages": [("user", "Extract from " + str(kwargs))]}

    extractor = DualExtractor(RunnableLambda(lambda _: AIMessage(content='{"nodes":[]}')))
    service = ExtractionService(extractor, extractor, results_dir=tmp_path)
    with pytest.raises(ValueError, match="relations"):
        asyncio.run(service._invoke_extraction_for_batch(
            [0], [{"source_id": 0, "chapter_id": 0, "text": "Поле."}],
        ))


@pytest.mark.parametrize("binding", [
    {"source_id": 1, "chapter_id": 1}, {"mention_source_ids": [1]},
])
def test_multiblock_mention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, binding: dict[str, Any]
) -> None:
    from langchain_core.documents import Document
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda
    from tools.preprocess_book.make_graph import extraction_service as module
    from tools.preprocess_book.make_graph.v2_io import load_results
    from tools.preprocess_book.prompts.extract_names import ExtractNames
    from tools.preprocess_book.prompts.extract_relations import ExtractRelations

    monkeypatch.setattr(module, "EXTRACTION_USE_SMALL_CHUNKS", False)
    monkeypatch.setattr(module, "EXTRACTION_CHAPTER_BATCH_SIZE", 2)
    raw = json.dumps({"nodes": [dict(node(1), actions=[], **binding)]})
    service = module.ExtractionService(
        ExtractNames(RunnableLambda(lambda _: AIMessage(content=raw))),
        ExtractRelations(RunnableLambda(lambda _: AIMessage(content='{"relations":[]}'))),
        results_dir=tmp_path,
    )
    docs = [
        Document(page_content=text, metadata={"source_id": sid})
        for sid, text in enumerate(["Свет.", "Василий."])
    ]
    service.extract_from_texts(docs)
    data, = load_results(tmp_path)
    assert data["nodes"][0]["mention_source_ids"] == [1]
    assert not load_results(tmp_path, max_files=1)
    graph = asyncio.run(pipeline(tmp_path).run_async())
    record, = graph.nodes.nodes.values()
    assert record.mention_source_ids == [1]
    assert not record.actions


@pytest.mark.parametrize("size,overlap", [(4000, 250), (90, 89)])
def test_whitespace_overlap_does_not_duplicate_trimmed_results(
    monkeypatch: pytest.MonkeyPatch, size: int, overlap: int,
) -> None:
    from tools.preprocess_book.make_graph import extraction_service as module

    monkeypatch.setattr(module, "EXTRACTION_SMALL_CHUNK_SIZE", size)
    monkeypatch.setattr(module, "EXTRACTION_SMALL_CHUNK_OVERLAP", overlap)
    for text in ("a" * 3800 + "\n\n" + "b" * 100 + "\n\n" * 2000 + "с",
                 "\n\n\n\nслово" * 300):
        spans = module.ExtractionService._small_chunk_spans(text)
        assert all(end > prev for (_, prev), (_, end) in zip(spans, spans[1:]))
        assert "".join(text.split()) == "".join(
            "".join(text[max(a, spans[i-1][1] if i else 0):b].split())
            for i, (a, b) in enumerate(spans)
        )
