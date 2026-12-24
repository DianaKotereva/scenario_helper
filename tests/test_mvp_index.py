from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.documents import Document

from src.utils.graph_search import (
    Action, AllBookNodes, AllBooksEdges, BookEdges, BookGraph, BookNode, Description,
)
from tools.preprocess_book.load_to_vectorstore import ChapterIndexer, DocumentPreparer
from tools.preprocess_book.load_to_vectorstore import chapter_indexer
from tools.preprocess_book.load_to_vectorstore.quality_gates import (
    validate_graph_documents, validate_non_chapter_documents,
)


def sample_graph() -> BookGraph:
    person = BookNode("Путник", "персонаж", actions=[
        Action("Увидел ворота", (0,)), Action("Подошёл к воротам", (0,)),
        Action("Вошёл в город", (2,)),
    ])
    edge = BookEdges("Путник", "Страж", [
        Description("Поприветствовал", "речь", (1,)),
        Description("Предъявил пропуск", "действие", (1,)),
    ])
    return BookGraph(
        AllBookNodes({"Путник": person, "Страж": BookNode("Страж", "персонаж")}),
        AllBooksEdges({("Путник", "Страж"): edge}),
    )


def chapters() -> list[Document]:
    return [
        Document(page_content=f"Текст {i}", metadata={"source": "book", "source_id": i})
        for i in range(3)
    ]


def test_prepared_groups() -> None:
    graph = sample_graph()
    preparer = DocumentPreparer(chunk_size=4)
    docs = preparer.prepare_all_documents(
        book_path=None, summaries_dir=None, book_graph=graph,
        include_book=False, include_summaries=False, include_graph=True,
    )
    assert validate_graph_documents(docs, graph) == {
        "total_docs": 3, "nodes_docs": 2, "relations_docs": 1,
        "node_facts": 3, "relation_facts": 2,
    }
    split = preparer.split_to_small_chunks(docs)
    assert validate_non_chapter_documents(split) == {"nodes": 2, "relations": 1}
    assert validate_graph_documents(split, graph)["total_docs"] == 3


@pytest.mark.parametrize("source", ["nodes", "relations"])
@pytest.mark.parametrize("defect", ["repeat", "source", "owner", "count", "loss", "text"])
def test_group_identity(source: str, defect: str) -> None:
    graph = sample_graph()
    docs = DocumentPreparer().load_graph_documents(graph)
    group = next(d for d in docs if d.metadata["source"] == source and d.metadata["fact_count"] == 2)
    meta = group.metadata
    if defect == "repeat":
        meta["fact_doc_uids"][0] = meta["fact_doc_uids"][1]
    elif defect == "source":
        meta.update(source_id=11, chapter_id=11)
    elif defect == "owner":
        meta["entity_name" if source == "nodes" else "relation_object_2"] = "Друг"
    elif defect == "text":
        group.page_content = group.page_content.rsplit("\n", 1)[0] + "\n- wrong"
    elif defect == "count":
        meta["fact_count"] = 1
    else:
        docs.remove(group)
    with pytest.raises(ValueError):
        validate_graph_documents(docs, graph)


@pytest.mark.parametrize("bad_id", [None, "1", True, 0])
def test_preflight_before_replacement(monkeypatch: pytest.MonkeyPatch, bad_id: object) -> None:
    writer = ChapterIndexer()
    create = Mock()
    monkeypatch.setattr(writer, "_create_index", create)
    data = chapters()
    data[1].metadata["source_id"] = bad_id
    with pytest.raises(ValueError):
        writer.index_chapters(data, force_reload=True)
    create.assert_not_called()


@pytest.mark.parametrize("defect", ["missing", "content", "duplicate", "bulk", "transport", "none"])
def test_confirm_exact_writes(monkeypatch: pytest.MonkeyPatch, defect: str) -> None:
    writer = ChapterIndexer()
    client = Mock()
    monkeypatch.setattr(writer, "_create_index", Mock())
    monkeypatch.setattr(writer, "_setup_opensearch_client", lambda: client)
    data = chapters()
    result = [
        {"found": True, "_id": str(i), "_source": {"source_id": i, "chapter_text": d.page_content}}
        for i, d in enumerate(data)
    ]
    bulk = Mock(return_value=(3, []))
    monkeypatch.setattr(chapter_indexer.helpers, "bulk", bulk)
    if defect == "bulk":
        bulk.return_value = (2, [{"index": {"_id": "1"}}])
    elif defect == "transport":
        bulk.side_effect = TimeoutError()
    elif defect == "missing":
        result.pop()
    elif defect == "content":
        result[0]["_source"]["chapter_text"] = "старая версия"
    elif defect == "duplicate":
        result[2] = result[1]
    client.mget.return_value = {"docs": result}
    if defect == "none":
        writer.index_chapters(data)
    else:
        with pytest.raises((RuntimeError, TimeoutError)):
            writer.index_chapters(data)


@pytest.mark.parametrize("fail", ["snapshot", "vector", "chapter", "none"])
def test_publish_only_complete_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    from importlib import import_module
    entry = import_module('tools.preprocess_book.main')
    from tools.preprocess_book import snapshot

    book = tmp_path / "book.txt"
    book.write_text("test", encoding="utf-8")
    manifest = tmp_path / "preprocess_manifest.json"
    manifest.write_text('{"source_hashes":{"0":"previous"}}', encoding="utf-8")
    original = manifest.read_bytes()
    args = ["preprocess", "--skip-extraction", "--book-path", str(book)]
    if fail == "snapshot":
        args += ["--export-snapshot", "--snapshot-validate", "--snapshot-output-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", args)
    for name in ("OUTPUT_DIR", "RESULTS_DIR", "SUMMARIES_DIR"):
        monkeypatch.setattr(entry, name, tmp_path / "empty" if name == "SUMMARIES_DIR" else tmp_path)
    for name in (
        "create_llm", "ExtractNames", "ExtractMissingNodes", "ExtractRelations",
        "Verification", "ExtractionService",
    ):
        monkeypatch.setattr(entry, name, Mock())
    monkeypatch.setattr(entry, "split_book", lambda _: chapters())
    monkeypatch.setattr(DocumentPreparer, "load_book_chunks", lambda self, path: chapters())
    pipeline = Mock()
    pipeline.return_value.run_async = AsyncMock(return_value=sample_graph())
    monkeypatch.setattr(entry, "VerificationPipelineV2", pipeline)
    monkeypatch.setattr(snapshot, "export_snapshot", Mock())
    monkeypatch.setattr(snapshot, "validate_snapshot", Mock(return_value={"status": "fail"}))
    vector, writer = Mock(), Mock()
    monkeypatch.setattr(entry, "VectorStoreLoader", lambda: vector)
    monkeypatch.setattr(entry, "ChapterIndexer", lambda: writer)
    if fail == "chapter":
        writer.index_chapters.side_effect = RuntimeError("partial")
    if fail == "vector":
        vector.load_documents.side_effect = TimeoutError()
    if fail == "none":
        entry.main()
        assert len(json.loads(manifest.read_text(encoding="utf-8"))["source_hashes"]) == 3
        entry.main()
        writer.index_chapters.assert_called_once()
        saved = manifest.read_bytes()
        monkeypatch.setattr(sys, "argv", args + ["--vectorstore-force-reload"])
        writer.index_chapters.side_effect = TimeoutError()
        with pytest.raises(SystemExit):
            entry.main()
        assert manifest.read_bytes() == saved
        monkeypatch.setattr(sys, "argv", args)
        writer.index_chapters.side_effect = None
        entry.main()
        assert writer.index_chapters.call_count == 3
        assert not manifest.with_suffix(".pending.json").exists()
    else:
        with pytest.raises(SystemExit) as caught:
            entry.main()
        assert caught.value.code != 0 and manifest.read_bytes() == original
        if fail == "snapshot":
            snapshot.validate_snapshot.assert_called_once()
        elif fail == "chapter":
            writer.index_chapters.assert_called_once()
        else:
            vector.load_documents.assert_called_once()


@pytest.mark.parametrize("case", ["skip", "fail", "bad_snapshot", "corrupt", "missing"])
def test_batch_index_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    from tools.preprocess_book import run_index_from_batch_graph as batch

    monkeypatch.chdir(tmp_path)
    book = tmp_path / "book.txt"
    book.write_text("test", encoding="utf-8")
    args = [
        "index", "--bookgraph-path", str(tmp_path / "graph.pkl"), "--book-path", str(book),
        "--summaries-dir", str(tmp_path / "missing"),
        "--snapshot-output-dir", str(tmp_path), "--validate-snapshot",
    ]
    if case == "skip":
        args += ["--skip-vector-index"]
    if case in {"corrupt", "missing"}:
        args += ["--results-dir", str(tmp_path)]
        folder = tmp_path / "_verification_chunks"
        folder.mkdir()
        (folder / "chunks_source_split_512tok.jsonl").write_text(
            "{" if case == "corrupt" else '{"source_id": 0, "text": "first"}', encoding="utf-8",
        )
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(batch.FileManager, "load_pickle", lambda _: sample_graph())
    monkeypatch.setattr(DocumentPreparer, "load_book_chunks", lambda self, path: chapters())
    vector, writer = Mock(), Mock()
    monkeypatch.setattr(batch, "VectorStoreLoader", lambda: vector)
    monkeypatch.setattr(batch, "ChapterIndexer", lambda: writer)
    monkeypatch.setattr(batch, "export_snapshot", Mock(return_value={}))
    monkeypatch.setattr(batch, "validate_snapshot", Mock(return_value={
        "status": "fail" if case == "bad_snapshot" else "ok",
    }))
    if case == "skip":
        batch.main()
        vector.load_documents.assert_not_called()
        writer.index_chapters.assert_called_once()
        report = json.loads((tmp_path / "indexing_report.json").read_text(encoding="utf-8"))
        assert report["status"] == "ok" and report["vector_index_status"]["skipped"]
    elif case == "bad_snapshot":
        with pytest.raises(RuntimeError, match="Snapshot validation failed"):
            batch.main()
        report = json.loads((tmp_path / "indexing_report.json").read_text(encoding="utf-8"))
        assert report["status"] == "fail"
    elif case == "fail":
        vector.load_documents.side_effect = TimeoutError()
        with pytest.raises(TimeoutError):
            batch.main()
        writer.index_chapters.assert_not_called()
    else:
        with pytest.raises(ValueError):
            batch.main()
        vector.load_documents.assert_not_called()


def test_empty_scene_roundtrip_through_both_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pickle
    from importlib import import_module

    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    from tools.preprocess_book import run_index_from_batch_graph as batch
    from tools.preprocess_book.make_graph import extraction_service as extraction

    monkeypatch.chdir(tmp_path)
    entry = import_module("tools.preprocess_book.main")
    source = tmp_path / "source.txt"
    source.write_text(
        "========== Раздел I\n" + "Рыцарь. " * 540 +
        "\n========== Раздел II\n" + "Дождь. " * 620, encoding="utf-8",
    )
    graph_path = tmp_path / "graph.pkl"
    results = tmp_path / "results"
    snapshot = tmp_path / "snapshot"
    monkeypatch.setenv("PREPROCESS_LLM_TRACE_DIR", str(tmp_path / "traces"))
    monkeypatch.setattr(entry, "RESULTS_DIR", results)
    monkeypatch.setattr(extraction, "RESULTS_DIR", results)
    monkeypatch.setattr(extraction, "EXTRACTION_USE_SMALL_CHUNKS", True)
    monkeypatch.setattr(extraction, "EXTRACTION_SMALL_CHUNK_SIZE", 4000)
    monkeypatch.setattr(extraction, "EXTRACTION_SMALL_CHUNK_OVERLAP", 0)

    def simulate(prompt: object) -> AIMessage:
        nodes = []
        if "Рыцарь." in str(prompt):
            nodes.append({"main_name": "Арно", "classification": "персонаж",
                          "actions": [], "alt_names": []})
        return AIMessage(content=json.dumps({"nodes": nodes, "relations": []}))

    monkeypatch.setattr(entry, "create_llm", lambda **kwargs: RunnableLambda(simulate))
    monkeypatch.setattr(sys, "argv", [
        "preprocess", "--book-path", str(source), "--output-path", str(graph_path),
        "--skip-vectorstore", "--v2-disable-llm-judge", "--v2-disable-bridge-merge",
        "--concurrency", "1",
    ])
    entry.main()
    graph = pickle.loads(graph_path.read_bytes())
    assert graph.processed_source_ids == [0, 1]
    assert graph.nodes.nodes and all(
        n.mention_source_ids == [0] and not n.actions for n in graph.nodes.nodes.values()
    )
    marker = results / "_extraction_coverage.json"
    coverage = json.loads(marker.read_text(encoding="utf-8"))
    assert coverage["status"] == "complete" and coverage["empty_chunk_ids"]
    assert coverage["completed_chunk_ids"]
    writer = Mock()
    monkeypatch.setattr(batch, "ChapterIndexer", lambda: writer)
    monkeypatch.setattr(sys, "argv", [
        "batch", "--skip-vector-index", "--book-path", str(source),
        "--bookgraph-path", str(graph_path), "--snapshot-output-dir", str(snapshot),
        "--results-dir", str(results), "--validate-snapshot",
        "--summaries-dir", str(tmp_path / "none"),
    ])
    batch.main()
    assert [c.metadata["source_id"] for c in writer.index_chapters.call_args.kwargs["chapters"]] == [0, 1]
    assert len((snapshot / "chapters.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    coverage["status"] = "partial"
    marker.write_text(json.dumps(coverage), encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete extraction"):
        batch.main()
    writer.index_chapters.assert_called_once()
