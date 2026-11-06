from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from src.utils.graph_search import Action, BookNode
from tools.preprocess_book.make_graph import extraction_service as extraction_module
from tools.preprocess_book.make_graph.extraction_service import ExtractionService
from tools.preprocess_book.make_graph.v2_models import CandidateScore, EntityCluster
from tools.preprocess_book.make_graph.v2_verification_pipeline import VerificationPipelineV2
from tools.preprocess_book.prompts.extract_names import ExtractNames
from tools.preprocess_book.prompts.extract_relations import ExtractRelations
from tools.preprocess_book.prompts.verificator import Verification
from tools.preprocess_book.services.extraction_trace import ExtractionTraceError


def node(name: str, description: str, sid: int = 17) -> dict:
    return {"main_name": name, "alt_names": [], "classification": "персонаж",
            "actions": [{"source_id": sid, "chapter_id": sid, "description": description}]}


@pytest.fixture
def paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("PREPROCESS_LLM_TRACE_DIR", str(tmp_path / "traces"))
    monkeypatch.setattr(extraction_module, "RESULTS_DIR", tmp_path / "results")
    return tmp_path


@pytest.mark.parametrize("mode", ["sync", "async", "batch", "chain"])
@pytest.mark.parametrize("valid", [True, False])
def test_all_prompt_entrypoints_save_raw_before_parsing(paths: Path, mode: str, valid: bool) -> None:
    raw = json.dumps({"nodes": [node("Nora", "Opened the gate")]}) if valid else "not JSON {"
    agent = ExtractNames(RunnableLambda(lambda _: AIMessage(content=raw)))
    kwargs = {"text": "Nora opened the gate.", "source_id": (17,)}
    try:
        if mode == "sync":
            agent.invoke(**kwargs)
        elif mode == "async":
            asyncio.run(agent.ainvoke(**kwargs))
        elif mode == "batch":
            asyncio.run(agent.batch([agent.make_user_prompt(**kwargs)], concurrency=1))
        else:
            agent.make_llm_chain().invoke(agent.make_user_prompt(**kwargs))
    except Exception:
        assert not valid
    responses = list(paths.glob("traces/extraction/*/*/response.json"))
    assert len(responses) == 1
    assert json.loads(responses[0].read_text(encoding="utf-8"))["raw_content"] == raw
    request = json.loads(responses[0].with_name("request.json").read_text(encoding="utf-8"))
    assert "Nora opened the gate." in json.dumps(request["messages"])
    assert request["context"]["source_ids"] == [17]
    assert request["context"]["chunk_id"]
    assert responses[0].with_name("parsed.json" if valid else "parse_error.json").exists()


@pytest.mark.parametrize("small_chunks", [True, False])
def test_service_preserves_lineage_through_clean(paths: Path, monkeypatch: pytest.MonkeyPatch, small_chunks: bool) -> None:
    monkeypatch.setattr(extraction_module, "EXTRACTION_USE_SMALL_CHUNKS", small_chunks)
    names = ExtractNames(RunnableLambda(lambda _: AIMessage(content=json.dumps({
        "nodes": [node("Nora", "Opened the gate"), node("Nora", "A child was born")]
    }))))
    relations = ExtractRelations(RunnableLambda(lambda _: AIMessage(content='{"relations":[]}')))
    service = ExtractionService(names, relations)
    service.extract_from_texts([Document(page_content="Nora opened the gate.", metadata={"source_id": 17})], concurrency=2)
    clean = json.loads(next(paths.glob("results/_batch_payloads/*.json")).read_text(encoding="utf-8"))
    assert len(clean["nodes"]) == 2
    assert all(item["extraction_ids"] for item in clean["nodes"])
    assert len({item["extraction_ids"][0] for item in clean["nodes"]}) == 2
    requests = [json.loads(p.read_text(encoding="utf-8")) for p in paths.glob("traces/extraction/*/*/request.json")]
    assert len(requests) == 2
    assert all(row["context"]["chapter_blocks"][0]["source_id"] == 17 for row in requests)


def test_raw_survives_processing_error_and_repeated_calls(paths: Path) -> None:
    agent = ExtractNames(RunnableLambda(lambda _: AIMessage(content='{"nodes":[]}')))
    def broken(_: object) -> object:
        raise ValueError("parse failed")
    agent._process_output = broken
    service = ExtractionService(agent, agent)
    for _ in range(2):
        with pytest.raises(ValueError):
            asyncio.run(service._invoke_raw_llm(agent.make_user_prompt(text="source", source_id=(2,))))
    assert len(list(paths.glob("traces/extraction/*/*/response.json"))) == 2
    assert len(list(paths.glob("traces/extraction/*/*/parse_error.json"))) == 2


def test_required_trace_failure_is_not_silenced(paths: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    occupied = paths / "occupied"
    occupied.write_text("file, not directory", encoding="utf-8")
    monkeypatch.setenv("PREPROCESS_LLM_TRACE_DIR", str(occupied))
    agent = ExtractNames(RunnableLambda(lambda _: AIMessage(content='{"nodes":[]}')))
    with pytest.raises(ExtractionTraceError):
        asyncio.run(agent.batch([agent.make_user_prompt(text="input", source_id=(2,))], concurrency=1))


def test_transport_retries_are_individually_recorded(paths: Path) -> None:
    import httpx
    from openai import APIConnectionError
    from tools.preprocess_book.services.extraction_trace import ainvoke_recorded
    count = 0
    options: list[int] = []
    class Model:
        max_retries = 2
        def model_copy(self, update: dict) -> Model:
            options.append(update["max_retries"])
            return self
        async def ainvoke(self, prompt: object) -> AIMessage:
            nonlocal count
            count += 1
            if count == 1:
                raise APIConnectionError(request=httpx.Request("POST", "https://example.test"))
            return AIMessage(content="raw success")
    agent = SimpleNamespace(llm=Model())
    result = asyncio.run(ainvoke_recorded(agent, ["input"], lambda raw: raw.content))
    assert result == "raw success" and options == [0]
    requests = list(paths.glob("traces/extraction/*/*/request.json"))
    assert sorted(json.loads(p.read_text(encoding="utf-8"))["attempt"] for p in requests) == [1, 2]
    assert len(list(paths.glob("traces/extraction/*/*/error.json"))) == 1
    assert len(list(paths.glob("traces/extraction/*/*/response.json"))) == 1


@pytest.mark.parametrize("method", ["_append_chunk_nodes_payload", "_append_missing_nodes_payload", "_merge_retry_payload"])
def test_same_event_and_homonyms_do_not_trigger_early_merge(paths: Path, method: str) -> None:
    service = ExtractionService(None, object())
    for left, right in [(node("Nora", "Joined the council"), node("Lena", "Joined the council")),
                        (node("Nora", "Was the grandfather"), node("Nora", "Was the newborn"))]:
        payload = getattr(service, method)({"nodes": [left]}, {"nodes": [right]})
        cleaned = service._normalize_result(payload, (17,))
        assert len(cleaned["nodes"]) == 2
        assert [n["actions"][0]["description"] for n in cleaned["nodes"]] == [left["actions"][0]["description"], right["actions"][0]["description"]]


@pytest.mark.parametrize("sources", [(3, 8), (25, 26), (101, 207)])
def test_snippets_follow_each_action_source(paths: Path, monkeypatch: pytest.MonkeyPatch, sources: tuple[int, int]) -> None:
    chunks = paths / "chunks.jsonl"
    chunks.write_text("".join(json.dumps({"source_id": sid, "chunk_id": f"ch{sid}_0", "text": f"Nora evidence {sid}"}) + "\n" for sid in sources), encoding="utf-8")
    monkeypatch.setenv("VERIFICATION_CHUNKS_JSONL_PATH", str(chunks))
    verifier = Verification(None)
    old = BookNode(main_name="Nora", classification="персонаж", actions=[Action(action="evidence", source_id=(sources[1],))])
    new = node("Nora", "evidence", sources[1])
    payload = json.loads(verifier.make_user_prompt(old, new, sources)["messages"][0][1])
    for side in ("existing_entity", "new_entity"):
        assert payload[side]["actions"][0]["source_id"] == sources[1]
        assert all(s["source_id"] == sources[1] for s in payload[side]["snippets"])
    new["actions"] = "Evidence without an individual source"
    payload = json.loads(verifier.make_user_prompt(old, new, sources)["messages"][0][1])
    assert payload["new_entity"]["actions"][0]["source_id"] is None
    assert payload["new_entity"]["snippets"] == []


def test_judge_and_repair_keep_sources_and_explicit_aliases(paths: Path) -> None:
    pipeline = VerificationPipelineV2(paths, paths / "graph.pkl", paths / "merge.jsonl", llm_enabled=False)
    cluster = EntityCluster("c1", "Nora", "персонаж", alt_names=["Norah"], actions=[("Opened gate", (19,))])
    captured: list[dict] = []
    async def verify(**kwargs: object) -> dict:
        captured.append(kwargs["new_node"])
        return {"is_same_entity": True, "confidence": "высокий"}
    pipeline.judge = SimpleNamespace(verify_async=verify)
    event = pipeline._build_event((17, 18, 19), 0, node("Norah", "Opened the gate", 19))
    candidate = CandidateScore("c1", 1, 1, 1, 1)
    result = asyncio.run(pipeline._judge_candidate_async(event, candidate, cluster))
    assert result["is_same"]
    assert pipeline._passes_non_identical_event_anchor_guard(event, cluster)
    assert captured[0]["actions"][0]["source_id"] == 19
    assert pipeline._repair_new_node_payload(cluster)["actions"][0]["source_id"] == 19


def test_parallel_extraction_uses_one_budget(paths: Path) -> None:
    active, peak = 0, 0
    async def answer(_: object) -> AIMessage:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return AIMessage(content='{"nodes":[],"relations":[]}')
    async def scenario() -> None:
        llm = RunnableLambda(answer)
        service = ExtractionService(ExtractNames(llm), ExtractRelations(llm))
        semaphore = asyncio.Semaphore(3)
        service._semaphore = semaphore
        pipeline = VerificationPipelineV2(paths, paths / "graph.pkl", paths / "merge.jsonl",
                                           llm_enabled=False, judge_concurrency=3, semaphore=semaphore)
        assert pipeline._judge_semaphore is service._semaphore
        await asyncio.gather(*(service._invoke_extraction_for_batch(
            [index], [{"source_id": index, "chapter_id": index, "text": "An excerpt"}],
        ) for index in range(12)))
    asyncio.run(scenario())
    assert peak == 3


def test_verified_alias_is_merged_in_graph(paths: Path) -> None:
    results = paths / "results"
    batches = results / "_batch_payloads"
    batches.mkdir(parents=True)
    original = node("Nora", "Opened the gate", 0)
    original["alt_names"] = ["Norah"]
    variant = node("Norah", "Closed the gate", 1)
    for index, record in enumerate([original, variant]):
        (batches / f"batch_{index:03d}_{index}_{index}.json").write_text(
            json.dumps({"nodes": [record], "relations": [], "summarization": ""}), encoding="utf-8",
        )
    pipeline = VerificationPipelineV2(results, paths / "graph.pkl", paths / "merge.jsonl", llm_enabled=False)
    async def verify(**kwargs: object) -> dict:
        return {"is_same_entity": True, "confidence": "высокий"}
    pipeline.judge = SimpleNamespace(verify_async=verify)
    graph = asyncio.run(pipeline.run_async())
    assert len(graph.nodes.nodes) == 1
    merged = next(iter(graph.nodes.nodes.values()))
    assert "Norah" in merged.alt_names
    assert {action.action for action in merged.actions} == {"Opened the gate", "Closed the gate"}


def test_legacy_utility_extractor_also_records_raw(paths: Path) -> None:
    from tools.preprocess_book.utils.make_llm import ExtractNames as LegacyExtractNames
    agent = LegacyExtractNames(RunnableLambda(lambda _: AIMessage(content="legacy raw")), "system")
    assert agent.invoke(text="legacy excerpt").content == "legacy raw"
    response = next(paths.glob("traces/extraction/*/*/response.json"))
    assert read_json(response)["raw_content"] == "legacy raw"


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))
