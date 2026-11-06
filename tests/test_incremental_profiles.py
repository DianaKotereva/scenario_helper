from __future__ import annotations

import asyncio
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.preprocess_book.make_graph.v2_cluster_manager import ClusterManager
from tools.preprocess_book.make_graph.v2_llm_judge import LLMJudge
from tools.preprocess_book.make_graph.v2_models import EntityCluster, NodeEvent
from tools.preprocess_book.make_graph.v2_verification_pipeline import VerificationPipelineV2
from tools.preprocess_book.services.entity_profiles import EntityProfileService
from tools.preprocess_book.snapshot.exporter import _extract_merged_entities_and_relations
from tools.preprocess_book.snapshot.profile_summarizer import generate_entity_profiles
from tools.preprocess_book.storage.storage import FileManager


class FakeLLM:
    def __init__(self) -> None:
        self.inputs: list[dict] = []
        self.fail = False

    async def ainvoke(self, messages: list) -> SimpleNamespace:
        if self.fail:
            raise RuntimeError('simulated failure')
        payload = json.loads(messages[-1].content)
        self.inputs.append(payload)
        return SimpleNamespace(content=' | '.join(f['text'] for f in payload['facts']), usage_metadata={})


def test_trace_is_valid_utf8_json_under_parallel_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from src.llm_core.llm_prompt_base import LLMBase
    monkeypatch.setenv('PREPROCESS_LLM_TRACE_DIR', str(tmp_path))
    obj = SimpleNamespace(llm=None)
    def write(index: int) -> None:
        LLMBase._write_llm_trace(obj, 'test', {'id': index}, 'Кириллица ' * 12000)
    with ThreadPoolExecutor(max_workers=40) as executor:
        list(executor.map(write, range(100)))
    entries = [json.loads(l) for l in (tmp_path / 'llm_calls.jsonl').read_text(encoding='utf-8').splitlines()]
    assert sorted(r['input']['id'] for r in entries) == list(range(100))
    assert all(r['output'] == 'Кириллица ' * 12000 for r in entries)


def test_raw_extraction_trace_preserves_model_response(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda
    from src.llm_core.llm_prompt_base import LLMBase
    from tools.preprocess_book.make_graph.extraction_service import ExtractionService
    monkeypatch.setenv('PREPROCESS_LLM_TRACE_DIR', str(tmp_path))
    extractor = SimpleNamespace(llm=RunnableLambda(lambda _: AIMessage(content='{"nodes":[]}')),
                               prompt_template=RunnableLambda(lambda value: value))
    extractor._process_output = lambda value: value
    extractor.parse_json_content = json.loads
    extractor._write_llm_trace = lambda *args: LLMBase._write_llm_trace(extractor, *args)
    service = ExtractionService(extractor, extractor_relations=extractor)
    result = asyncio.run(service._invoke_raw_llm({'messages': [('user', 'input')]}))
    assert result == {"nodes": []}
    response_path = next(tmp_path.glob('extraction/*/*/response.json'))
    trace = json.loads(response_path.read_text(encoding='utf-8'))
    assert trace['raw_content'] == '{"nodes":[]}'
    parsed = json.loads(response_path.with_name('parsed.json').read_text(encoding='utf-8'))
    assert parsed == result


def test_profile_preserves_old_facts_updates_dirty_only_and_fails_explicitly(tmp_path: Path) -> None:
    async def scenario() -> None:
        llm = FakeLLM()
        service = EntityProfileService(llm, asyncio.Semaphore(2), tmp_path / 'trace.jsonl')
        c = EntityCluster('id-1', 'Person', 'персонаж', actions=[('old evidence', (0,))])
        assert await service.update(c, {0})
        assert not await service.update(c, {0})
        c.actions.append(('new evidence', (10,)))
        assert await service.update(c, {0, 10})
        assert c.profile_version == 2 and c.profile_source_ids == [0, 10]
        assert len(llm.inputs[-1]['facts']) == 2
        assert llm.inputs[-1]['previous_profile'] == 'old evidence'
        previous = asdict(c)
        c.actions.append(('later evidence', (20,)))
        with pytest.raises(ValueError):
            await service.update(c, {0, 10})
        llm.fail = True
        with pytest.raises(RuntimeError):
            await service.update(c, {0, 10, 20})
        assert c.profile_summary == previous['profile_summary']
        assert c.profile_version == 2
    asyncio.run(scenario())


def write_batches(directory: Path, count: int, batch_size: int = 5, empty: bool = False) -> None:
    directory.mkdir(parents=True)
    for idx, start in enumerate(range(0, count, batch_size)):
        end = min(count, start + batch_size) - 1
        node = dict(main_name='Example Person', alt_names=[], classification='персонаж',
                    actions=[dict(source_id=s, chapter_id=s, description=f'fact {s}') for s in range(start, end + 1)])
        (directory / f'batch_{idx:03d}_{start}_{end}.json').write_text(
            json.dumps(dict(nodes=[] if empty else [node], relations=[])), encoding='utf-8')


@pytest.mark.parametrize('count', [9, 10, 20, 23, 30])
def test_boundaries_and_profiles_reach_later_merge(tmp_path: Path, count: int) -> None:
    async def scenario() -> None:
        results = tmp_path / 'results'
        write_batches(results / '_batch_payloads', count)
        service = EntityProfileService(FakeLLM(), asyncio.Semaphore(2), tmp_path / 'profiles.jsonl')
        pipeline = VerificationPipelineV2(results, tmp_path / 'graph.pkl', tmp_path / 'decisions.jsonl',
            llm_enabled=False, enable_bridge_merge=False, summary_interval=10, profile_service=service)
        observed: list[tuple[int, int]] = []
        async def judge(cluster, new_node, source_id):
            observed.append((min(source_id), cluster.profile_version))
            return dict(is_same_entity=True, confidence='high', hard_conflict_flags=[], key_evidence=[])
        pipeline.judge.verify_async = judge
        graph = await pipeline.run_async()
        traces = [json.loads(l) for l in (tmp_path / 'decisions.jsonl').read_text(encoding='utf-8').splitlines()]
        boundaries = [len(r['completed_source_ids']) for r in traces if r.get('reason') == 'chapter_boundary']
        assert boundaries == list(range(10, count + 1, 10))
        assert all(version == 0 for source, version in observed if source < 10)
        assert all(version > 0 for source, version in observed if source >= 10)
        sources = {s for node in graph.nodes.nodes.values() for a in node.actions for s in a.source_id}
        assert sources == set(range(count))
        assert all(n.profile_summary for n in graph.nodes.nodes.values())
    asyncio.run(scenario())


def test_empty_chapters_count_and_crossing_batch_rejected(tmp_path: Path) -> None:
    results = tmp_path / 'results'
    write_batches(results / '_batch_payloads', 10, empty=True)
    service = EntityProfileService(FakeLLM(), asyncio.Semaphore(2), tmp_path / 'profiles.jsonl')
    pipeline = VerificationPipelineV2(results, tmp_path / 'graph.pkl', tmp_path / 'decisions.jsonl',
        llm_enabled=False, enable_bridge_merge=False, summary_interval=10, profile_service=service)
    asyncio.run(pipeline.run_async())
    assert pipeline._completed_profile_sources == set(range(10))
    with pytest.raises(ValueError, match='crosses'):
        pipeline._validate_profile_boundaries([{'_source_id': tuple(range(6))}, {'_source_id': tuple(range(6, 12))}])
    pipeline.max_files = 10
    with pytest.raises(ValueError, match='Incomplete'):
        pipeline._validate_profile_boundaries([{'_source_id': tuple(range(5))}])


def test_corrupt_batch_is_not_counted_as_success(tmp_path: Path) -> None:
    from tools.preprocess_book.make_graph.v2_io import load_results
    batch_dir = tmp_path / '_batch_payloads'
    batch_dir.mkdir()
    (batch_dir / 'batch_000_0_4.json').write_text('{broken', encoding='utf-8')
    with pytest.raises(json.JSONDecodeError):
        load_results(tmp_path, include_empty=True)


def test_merge_requires_profile_rebuild(tmp_path: Path) -> None:
    async def scenario() -> None:
        manager = ClusterManager()
        ids = [manager.create_cluster(NodeEvent((i,), i, 'Person', [], [], 'персонаж', f'fact {i}', i)) for i in range(2)]
        llm = FakeLLM()
        service = EntityProfileService(llm, asyncio.Semaphore(2), tmp_path / 'profiles.jsonl')
        for cluster in manager.clusters.values():
            await service.update(cluster, {0, 1})
        manager.merge_clusters(*ids)
        assert await service.update(manager.clusters[ids[0]], {0, 1})
        assert len(llm.inputs[-1]['facts']) == 2
        assert manager.clusters[ids[0]].profile_version == 2
    asyncio.run(scenario())


def test_profile_serialization_verifier_and_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tools.preprocess_book.prompts.verificator import Verification
    from src.utils.graph_search import AllBookNodes, AllBooksEdges, BookGraph
    c = EntityCluster('id-1', 'Same Name', 'персонаж', actions=[('evidence', (0,))],
                      profile_summary='saved profile', profile_version=2, profile_source_ids=[0])
    node = LLMJudge._cluster_to_book_node(c)
    verifier = Verification(llm=None)
    verifier._chunk_index_by_source_id = {}
    prompt = verifier.make_user_prompt(node=node, new_node={'main_name': 'Same Name', 'actions': 'new fact'}, source_id=(10,))
    payload = json.loads(prompt['messages'][0][1])
    assert payload['existing_entity']['profile']['summary'] == 'saved profile'
    assert payload['existing_entity']['actions']
    c.cluster_id = 'id-2'
    c.profile_summary = 'other profile'
    other = LLMJudge._cluster_to_book_node(c)
    graph_path = tmp_path / 'graph.pkl'
    FileManager.save_pickle(BookGraph(AllBookNodes({'first': node, 'second': other}, {}), AllBooksEdges({})), graph_path)
    entities, _, index = _extract_merged_entities_and_relations(graph_path)
    assert len({e.entity_id for e in entities}) == 2
    assert [e.profile_summary for e in entities] == ['saved profile', 'other profile']
    assert [e.profile_summary for e in index] == ['saved profile', 'other profile']
    for name, rows in [('entities_merged.jsonl', entities), ('entity_chapter_index.jsonl', index)]:
        (tmp_path / name).write_text(''.join(json.dumps(asdict(r)) + '\n' for r in rows), encoding='utf-8')
    monkeypatch.setattr('tools.preprocess_book.snapshot.profile_summarizer.create_llm', lambda **kwargs: None)
    # A Runnable is still required to construct the legacy chain, but it must never be called.
    from langchain_core.runnables import RunnableLambda
    def unexpected(_):
        raise AssertionError('Incremental profile must not be regenerated')
    monkeypatch.setattr('tools.preprocess_book.snapshot.profile_summarizer.create_llm', lambda **kwargs: RunnableLambda(unexpected))
    asyncio.run(generate_entity_profiles(snapshot_dir=tmp_path))
    final = [json.loads(l) for l in (tmp_path / 'entities_merged.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [r['profile_summary'] for r in final] == ['saved profile', 'other profile']


def test_export_writes_actual_profile_consumer_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.utils.graph_search import AllBookNodes, AllBooksEdges, BookGraph
    from tools.preprocess_book.snapshot.exporter import export_snapshot
    c = EntityCluster('stable-id', 'Person', 'персонаж', actions=[('fact', (0,))],
                      profile_summary='profile', profile_version=1, profile_source_ids=[0])
    graph = BookGraph(AllBookNodes({'Person': LLMJudge._cluster_to_book_node(c)}, {}), AllBooksEdges({}))
    graph_path = tmp_path / 'graph.pkl'
    FileManager.save_pickle(graph, graph_path)
    book = tmp_path / 'book.txt'
    book.write_text('A chapter about Person.', encoding='utf-8')
    export_snapshot(output_dir=tmp_path / 'snapshot', book_path=book, merged_graph_path=graph_path)
    entity = json.loads((tmp_path / 'snapshot/entities_merged.jsonl').read_text(encoding='utf-8'))
    assert entity['profile_summary'] == 'profile'
    assert entity['metadata']['cluster_id'] == 'stable-id'
    assert (tmp_path / 'snapshot/relations_merged.jsonl').exists()
