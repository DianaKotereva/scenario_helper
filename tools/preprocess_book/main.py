#!/usr/bin/env python3
"""
Единая точка входа для процесса раскладки книги в граф знаний.

Использование:
    python -m tools.preprocess_book.main --book-path data/Ten-i-Plama.txt --output-path data/bookgraph.pkl
"""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.output_parsers import JsonOutputParser
from tools.preprocess_book.config.preprocess_settings import (
    OUTPUT_DIR,
    SUMMARIES_DIR,
    VECTORSTORE_CHUNK_SIZE,
    VECTORSTORE_PICKLE_PATH,
    PARALLEL_CONCURRENCY,
    RESULTS_DIR,
    GRAPH_NODES_DIR,
    GRAPH_RELATIONS_DIR,
)
from tools.preprocess_book.load_to_vectorstore import (
    ChapterIndexer,
    DocumentPreparer,
    VectorStoreLoader,
)
from tools.preprocess_book.load_to_vectorstore.chunk_splitter import split_text
from tools.preprocess_book.load_to_vectorstore.quality_gates import (
    validate_chapters,
    validate_graph_documents,
    validate_non_chapter_documents,
)
from tools.preprocess_book.make_graph.extraction_service import ExtractionService
from tools.preprocess_book.make_summaries import (
    SummarizationPrompt,
    SummarizationService,
)
from tools.preprocess_book.make_graph.v2_quality_gates import evaluate_merge_quality
from tools.preprocess_book.make_graph.v2_verification_pipeline import VerificationPipelineV2
from tools.preprocess_book.build_relations_pair_summaries import build_relations_pair_summaries
from tools.preprocess_book.prompts.extract_names import ExtractNames
from tools.preprocess_book.prompts.extract_missing_nodes import ExtractMissingNodes
from tools.preprocess_book.prompts.extract_relations import ExtractRelations
from tools.preprocess_book.prompts.verificator import Verification
from tools.preprocess_book.storage.storage import FileManager
from tools.preprocess_book.utils.llm_factory import create_llm
from tools.preprocess_book.utils.text_loader import load_book, split_book

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("preprocess_book.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


def _source_hash_map(documents):
    by_source = {}
    for doc in documents:
        source_id = doc.metadata.get("source_id")
        if not isinstance(source_id, int):
            continue
        uid = str(doc.metadata.get("doc_uid", ""))
        row = f"{uid}|{doc.page_content}"
        by_source.setdefault(source_id, []).append(row)

    res = {}
    for source_id, rows in by_source.items():
        payload = "\n".join(sorted(rows))
        res[source_id] = hashlib.sha1(payload.encode("utf-8")).hexdigest()
    return res


def _load_manifest(path: Path):
    if not path.exists():
        return {"source_hashes": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"source_hashes": {}}


def _save_manifest(path: Path, source_hashes):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(
        json.dumps({"source_hashes": source_hashes}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pending.replace(path)


def _detect_changed_source_ids(current_hashes, previous_hashes):
    current_keys = set(current_hashes.keys())
    previous_keys = set(previous_hashes.keys())
    changed = {
        sid
        for sid in current_keys
        if previous_hashes.get(str(sid)) != current_hashes.get(sid)
    }
    removed = {int(sid) for sid in previous_keys - {str(i) for i in current_keys}}
    return sorted(changed | removed)


def _build_small_chunks_from_source_chapters(
    texts,
    token_chunk_size: int = 512,
):
    rows = []
    for doc in texts:
        sid = doc.metadata.get("source_id")
        if not isinstance(sid, int):
            continue
        cid = int(doc.metadata.get("chapter_id", sid))
        chapter_text = str(doc.page_content or "")
        chunks = split_text(chapter_text, chunk_size=max(32, int(token_chunk_size)))
        for idx, chunk_text in enumerate(chunks):
            rows.append(
                {
                    "chunk_id": f"ch{sid}_{idx}",
                    "text": chunk_text,
                    "source_id": sid,
                    "chapter_id": cid,
                    "metadata": {
                        "chunk_index": idx,
                        "token_chunk_size": int(token_chunk_size),
                        "origin": "split_book_source_id_then_512tok",
                    },
                }
            )
    return rows


def _write_jsonl(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _verification_chunks_to_documents(rows) -> list[Document]:
    docs: list[Document] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        source_id = row.get("source_id")
        chapter_id = row.get("chapter_id", source_id)
        text = str(row.get("text", "") or "")
        chunk_id = str(row.get("chunk_id", "") or "")
        if not isinstance(source_id, int) or not text:
            continue
        metadata = {
            "source": "book",
            "source_id": int(source_id),
            "chapter_id": int(chapter_id) if isinstance(chapter_id, int) else int(source_id),
            "chunk_id": chunk_id,
            "doc_uid": f"book_chunk::{chunk_id or source_id}",
            "origin": "verification_chunks",
        }
        docs.append(Document(page_content=text, metadata=metadata))
    return docs


def main():
    """Основная функция для обработки книги и построения графа."""
    parser = argparse.ArgumentParser(
        description="Обработка книги и построение графа знаний"
    )
    parser.add_argument(
        "--book-path", type=str, required=True, help="Путь к файлу с книгой"
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="Путь для сохранения финального графа (по умолчанию data/bookgraph.pkl)",
    )
    parser.add_argument(
        "--llm-type",
        type=str,
        default=None,
        help="Тип LLM (deepseek или chatgpt). По умолчанию из настроек",
    )
    parser.add_argument(
        "--skip-extraction",
        action="store_true",
        help="Пропустить этап экстракции и использовать существующие результаты",
    )
    parser.add_argument(
        "--create-summaries",
        action="store_true",
        help="Создать суммаризации глав книги",
    )
    parser.add_argument(
        "--summaries-output-dir",
        type=str,
        default=None,
        help="Директория для сохранения суммаризаций (по умолчанию tools/preprocess_book/summaries)",
    )
    parser.add_argument(
        "--load-to-vectorstore",
        dest="load_to_vectorstore",
        action="store_true",
        default=True,
        help="Load documents (book, summaries, graph) into vectorstore and chapters index (enabled by default)",
    )
    parser.add_argument(
        "--skip-vectorstore",
        dest="load_to_vectorstore",
        action="store_false",
        help="Skip loading documents into vectorstore and chapters index",
    )
    parser.add_argument(
        "--vectorstore-pickle-path",
        type=str,
        default=None,
        help="Путь к pickle файлу для сохранения документов (по умолчанию data/all_langchain_chunks.pkl)",
    )
    parser.add_argument(
        "--vectorstore-force-reload",
        action="store_true",
        help="Принудительная перезагрузка индекса векторного хранилища",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Быстрый отладочный режим (не более 5 глав)",
    )
    parser.add_argument(
        "--max-chapters",
        type=int,
        default=0,
        help="Ограничить количество обрабатываемых глав (0 = все)",
    )
    parser.add_argument(
        "--export-snapshot",
        action="store_true",
        help="Экспортировать snapshot jsonl (chapters/chunks/entities/relations/index)",
    )
    parser.add_argument(
        "--snapshot-output-dir",
        type=str,
        default=None,
        help="Директория для snapshot-файлов (по умолчанию tools/preprocess_book/_snapshot)",
    )
    parser.add_argument(
        "--snapshot-max-files",
        type=int,
        default=0,
        help="Ограничение числа файлов для snapshot (0 = все обработанные главы)",
    )
    parser.add_argument(
        "--snapshot-validate",
        action="store_true",
        help="Запустить валидацию snapshot и сохранить validation_report.json",
    )
    parser.add_argument(
        "--skip-relations-pair-summaries",
        action="store_true",
        help="Skip building relations_pair_summaries.jsonl after snapshot export.",
    )


    parser.add_argument(
        "--concurrency",
        type=int,
        default=PARALLEL_CONCURRENCY,
        help="Единый лимит параллелизма для экстракции и верификации (judge).",
    )
    parser.add_argument(
        "--merge-decisions-log-path",
        type=str,
        default=None,
        help="JSONL path for merge decision traces (v2like).",
    )
    parser.add_argument(
        "--v2-top-k",
        type=int,
        default=5,
        help="Top-k candidates for v2like merge.",
    )
    parser.add_argument(
        "--v2-disable-llm-judge",
        action="store_true",
        help="Disable LLM judge in v2like merge (debug only).",
    )
    parser.add_argument(
        "--v2-disable-bridge-merge",
        action="store_true",
        help="Disable repair/bridge merge pass in v2like merge.",
    )
    parser.add_argument(
        "--v2-verification-last-n",
        type=int,
        default=None,
        help="(legacy) How many last actions of existing entity to pass into merge verifier (negative = take from tail, 0 = full list).",
    )
    parser.add_argument(
        "--v2-verification-last-actions",
        type=int,
        default=50,
        help="Количество последних действий в биографии для верификации (по умолчанию 50).",
    )
    parser.add_argument(
        "--baseline-graph-path",
        type=str,
        default=None,
        help="Optional baseline graph pickle for merge quality comparison.",
    )
    parser.add_argument(
        "--enforce-merge-gates",
        action="store_true",
        help="Fail run when merge quality gates detect degradation.",
    )
    parser.add_argument(
        "--merge-quality-report-path",
        type=str,
        default=None,
        help="Path to save merge quality report JSON.",
    )
    parser.add_argument(
        "--max-relation-drop-ratio",
        type=float,
        default=0.45,
        help="Maximum allowed relation evidence drop ratio vs baseline.",
    )

    parser.add_argument(
        "--entity-summary-interval", type=int, default=0,
        help="Update character profiles after N chapters and use them in merge (0 disables; use 10).",
    )
    args = parser.parse_args()
    if args.snapshot_validate:
        args.export_snapshot = True

    book_path = Path(args.book_path)
    if args.output_path:
        output_path = Path(args.output_path)
    else:
        output_path = OUTPUT_DIR / "bookgraph.pkl"

    chapter_limit = None
    if args.debug:
        requested_limit = args.max_chapters if args.max_chapters > 0 else 5
        chapter_limit = min(requested_limit, 5)
        logger.info(
            "Debug mode: processing only %s chapters (hard cap 5)", chapter_limit
        )
    elif args.max_chapters > 0:
        chapter_limit = args.max_chapters
        logger.info("Chapter limit enabled: %s", chapter_limit)

    run_concurrency = max(1, int(args.concurrency or 1))
    judge_concurrency = run_concurrency
    verification_last_n = (
        int(args.v2_verification_last_n)
        if args.v2_verification_last_n is not None
        else -max(1, int(args.v2_verification_last_actions))
    )

    try:
        # Инициализация LLM
        logger.info("Инициализация LLM...")
        llm = create_llm(llm_type=args.llm_type)

        # Создание промптов
        logger.info("Создание промптов...")
        json_parser = JsonOutputParser()
        extractor = ExtractNames(llm=llm)
        extractor_missing_nodes = ExtractMissingNodes(llm=llm)
        extractor_relations = ExtractRelations(llm=llm)
        snippets_top_k = max(1, int(getattr(args, "v2_verification_snippets_top_k", 3) or 3))
        verificator = Verification(llm=llm, parser=json_parser, snippets_top_k=snippets_top_k)

        # Инициализация сервисов
        logger.info("Инициализация сервисов...")
        budget = asyncio.Semaphore(run_concurrency)
        extraction_service = ExtractionService(
            semaphore=budget,
            extractor=extractor,
            extractor_relations=extractor_relations,
            extractor_missing_nodes=extractor_missing_nodes,
        )

        # Этап 1: Загрузка и разбиение книги на ГЛАВЫ
        # Важно: разбиение происходит на главы (большие части по разделителям),
        # а не на маленькие чанки. Маленькие чанки создаются только для vectorstore.
        logger.info("Этап 1: Загрузка и разбиение книги на главы...")
        book_text = load_book(book_path)
        # split_book по умолчанию разбивает на главы (split_into_chunks=False)
        texts = split_book(book_text)
        if chapter_limit:
            texts = texts[:chapter_limit]
        logger.info(f"Книга разбита на {len(texts)} глав")

        # Small chunks для сниппетов/верификации (и downstream OpenSearch):
        # source_id строго наследуется из split_book.
        verification_chunks_dir = RESULTS_DIR / "_verification_chunks"
        verification_chunks_path = verification_chunks_dir / "chunks_source_split_512tok.jsonl"
        verification_chunks = _build_small_chunks_from_source_chapters(
            texts=texts,
            token_chunk_size=512,
        )
        _write_jsonl(verification_chunks, verification_chunks_path)
        os.environ["VERIFICATION_CHUNKS_JSONL_PATH"] = str(verification_chunks_path)
        logger.info(
            "Verification chunks prepared: %s chunks=%s",
            verification_chunks_path,
            len(verification_chunks),
        )

        if not args.skip_extraction and args.create_summaries:
            logger.info("Этап 1.5: Создание суммаризаций глав...")
            summaries_output_dir = (
                Path(args.summaries_output_dir)
                if args.summaries_output_dir
                else SUMMARIES_DIR
            )
            summaries_output_dir.mkdir(parents=True, exist_ok=True)

            summarization_prompt = SummarizationPrompt(llm=llm)
            summarization_service = SummarizationService(summarization_prompt)
            summaries = summarization_service.create_summaries(
                texts, summaries_output_dir, concurrency=run_concurrency
            )

            logger.info(f"Создано {len([s for s in summaries if s])} суммаризаций")
            logger.info(f"Суммаризации сохранены в: {summaries_output_dir}")

        decisions_log_path = (
            Path(args.merge_decisions_log_path)
            if args.merge_decisions_log_path
            else output_path.with_suffix(".merge_decisions.jsonl")
        )
        decisions_log_path.parent.mkdir(parents=True, exist_ok=True)

        pipeline = VerificationPipelineV2(
            expected_source_ids={doc.metadata["source_id"] for doc in texts},
            semaphore=budget,
            results_dir=RESULTS_DIR,
            output_path=output_path,
            logs_path=decisions_log_path,
            top_k=max(1, int(args.v2_top_k)),
            llm_type=args.llm_type,
            llm_enabled=not args.v2_disable_llm_judge,
            max_files=chapter_limit if chapter_limit and chapter_limit > 0 else None,
            enable_bridge_merge=not args.v2_disable_bridge_merge,
            judge_concurrency=judge_concurrency,
            verification_last_n=verification_last_n,
            verification_snippets_top_k=snippets_top_k,
            summary_interval=args.entity_summary_interval,
        )
        # Both stages must share a concurrency limit and its owning event loop.
        with ThreadPoolExecutor(max_workers=run_concurrency) as pool, asyncio.Runner() as runner:
            runner.get_loop().set_default_executor(pool)
            if not args.skip_extraction:
                logger.info("Этап 2: Экстракция сущностей и отношений из глав книги...")
                extraction_outputs = runner.run(
                    extraction_service.extract_from_texts_async(texts, concurrency=run_concurrency)
                )
                logger.info("Обработано %s глав", len(extraction_outputs))
            logger.info("Этап 3: Построение графа из результатов экстракции")
            book_graph = runner.run(pipeline.run_async())
        logger.info(
            "v2like merge completed: nodes=%s relations=%s logs=%s",
            len(book_graph.nodes.nodes),
            len(book_graph.relationships.relationships),
            decisions_log_path,
        )

        baseline_graph = None
        if args.baseline_graph_path:
            baseline_path = Path(args.baseline_graph_path)
            if not baseline_path.exists():
                raise FileNotFoundError(f"Baseline graph not found: {baseline_path}")
            baseline_graph = FileManager.load_pickle(baseline_path)

        if baseline_graph is not None or args.enforce_merge_gates:
            quality_report = evaluate_merge_quality(
                graph=book_graph,
                baseline_graph=baseline_graph,
                max_relation_drop_ratio=float(args.max_relation_drop_ratio),
            )
            quality_report_path = (
                Path(args.merge_quality_report_path)
                if args.merge_quality_report_path
                else output_path.with_suffix(".merge_quality.json")
            )
            quality_report_path.parent.mkdir(parents=True, exist_ok=True)
            quality_report_path.write_text(
                json.dumps(quality_report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            logger.info("Merge quality report saved to %s", quality_report_path)
            if quality_report.get("warnings"):
                logger.warning("Merge quality warnings: %s", quality_report["warnings"])
            if args.enforce_merge_gates and not quality_report.get("passed", False):
                raise RuntimeError(
                    "Merge quality gates failed: "
                    + "; ".join(quality_report.get("violations", []))
                )

        logger.info(f"Сохранение графа в {output_path}...")
        FileManager.save_pickle(book_graph, output_path)

        logger.info("Граф сохранён")
        logger.info(f"Результаты сохранены в: {output_path}")

        # Этап 4: Загрузка в векторное хранилище (если запрошено)
        if args.load_to_vectorstore:
            logger.info("Этап 4: Загрузка документов в векторное хранилище...")

            try:
                # Определяем пути
                vectorstore_pickle_path = (
                    Path(args.vectorstore_pickle_path)
                    if args.vectorstore_pickle_path
                    else VECTORSTORE_PICKLE_PATH
                )
                summaries_dir = (
                    Path(args.summaries_output_dir)
                    if args.summaries_output_dir
                    else SUMMARIES_DIR
                )

                # Создаем DocumentPreparer
                preparer = DocumentPreparer(chunk_size=VECTORSTORE_CHUNK_SIZE)

                # Подготавливаем все документы
                logger.info("Подготовка документов для загрузки...")
                all_documents = preparer.prepare_all_documents(
                    book_path=book_path,
                    summaries_dir=summaries_dir if summaries_dir.exists() else None,
                    book_graph=book_graph,
                    include_book=True,
                    include_summaries=summaries_dir.exists(),
                    include_graph=True,
                )
                graph_docs = [
                    doc for doc in all_documents
                    if doc.metadata.get("source") in {"nodes", "relations"}
                ]
                graph_stats = validate_graph_documents(graph_docs, book_graph)
                logger.info("Graph quality gate passed: %s", graph_stats)

                # Отделяем главы от остальных документов
                logger.info("Разделение глав и остальных документов...")
                # Respect the same chapter range as extraction, even in debug mode.
                chapters = preparer.get_chapters(all_documents)[:chapter_limit]
                if [(c.metadata["source_id"], c.page_content) for c in chapters] != [
                    (c.metadata["source_id"], c.page_content) for c in texts
                ]:
                    raise ValueError("Chapter input changed during preprocessing")
                selected_ids = {c.metadata["source_id"] for c in chapters}
                other_documents = [
                    doc for doc in all_documents if doc.metadata.get("source") != "book"
                    and (doc.metadata.get("source") != "summary"
                         or doc.metadata.get("source_id") in selected_ids)
                ]
                if any(doc.metadata.get("source_id") not in selected_ids for doc in graph_docs):
                    raise ValueError("Graph contains a source outside the requested chapters")
                chapter_gate_stats = validate_chapters(chapters)
                logger.info(
                    "Chapters quality gate passed: chapters_count=%s",
                    chapter_gate_stats["chapters_count"],
                )
                other_gate_stats = validate_non_chapter_documents(other_documents) if other_documents else {}
                logger.info(
                    "Non-chapter quality gate passed: %s",
                    other_gate_stats,
                )
                logger.info(
                    f"Найдено {len(chapters)} глав и {len(other_documents)} других документов"
                )

                # Важно: для глав книги переиспользуем те же chunks, что и для snippets/verification.
                # Это исключает расхождение между verification chunks и index chunks.
                logger.info(
                    "Разбиение документов на чанки: главы из verification_chunks, прочее через splitter..."
                )
                split_other_docs = preparer.split_to_small_chunks(
                    other_documents,
                    include_chapters=False,
                )
                chapter_chunk_docs = _verification_chunks_to_documents(verification_chunks)
                split_docs = split_other_docs + chapter_chunk_docs
                split_gate_stats = validate_non_chapter_documents(split_docs)
                logger.info("Split documents quality gate passed: %s", split_gate_stats)

                # Incremental rebuild by changed source_id hashes.
                manifest_path = OUTPUT_DIR / "preprocess_manifest.json"
                if {d.metadata["source_id"] for d in chapter_chunk_docs} != selected_ids:
                    raise ValueError("Book chunks do not cover the requested chapters")
                current_hashes = _source_hash_map(split_docs + chapters)
                previous_hashes = _load_manifest(manifest_path).get("source_hashes", {})
                changed_source_ids = _detect_changed_source_ids(
                    current_hashes=current_hashes,
                    previous_hashes=previous_hashes,
                )
                # A failed forced rewrite can invalidate an otherwise identical
                # manifest. Revisit affected IDs even on a normal retry.
                pending_path = manifest_path.with_suffix(".pending.json")
                if pending_path.exists():
                    pending_ids = set(json.loads(pending_path.read_text(encoding="utf-8")))
                    changed_source_ids = sorted(set(changed_source_ids) | pending_ids)
                if args.vectorstore_force_reload:
                    changed_source_ids = sorted(current_hashes.keys())

                if changed_source_ids:
                    pending_path.write_text(json.dumps(changed_source_ids), encoding="utf-8")
                    split_docs = [
                        d for d in split_docs if d.metadata.get("source_id") in changed_source_ids
                    ]
                    chapters = [
                        c for c in chapters if c.metadata.get("source_id") in changed_source_ids
                    ]
                    logger.info(
                        "Incremental mode: changed source_ids=%s, docs=%s, chapters=%s",
                        len(changed_source_ids),
                        len(split_docs),
                        len(chapters),
                    )
                else:
                    logger.info("Incremental mode: no changes detected, skip indexing")
                    split_docs = []
                    chapters = []

                # Загружаем чанки в векторное хранилище
                if split_docs:
                    logger.info("Загрузка чанков в векторное хранилище...")
                    loader = VectorStoreLoader()
                    loader.load_documents(
                        documents=split_docs,
                        output_pickle_path=vectorstore_pickle_path,
                        force_reload=args.vectorstore_force_reload,
                        changed_source_ids=changed_source_ids,
                    )
                    logger.info("Чанки успешно загружены в векторное хранилище!")
                    logger.info(f"Pickle файл сохранен в: {vectorstore_pickle_path}")
                else:
                    logger.info("Чанки не изменились, загрузка в vectorstore пропущена")

                # Сохраняем главы в отдельный обычный ES индекс (не векторный)
                if chapters:
                    logger.info(
                        f"Сохранение {len(chapters)} глав в отдельный ES индекс..."
                    )
                    chapter_indexer = ChapterIndexer()
                    chapter_indexer.index_chapters(
                        chapters=chapters,
                        force_reload=args.vectorstore_force_reload,
                    )
                    logger.info("Главы успешно сохранены в ES индекс!")
                else:
                    logger.warning(
                        "Главы не найдены, пропускаем сохранение в ES индекс"
                    )

            except Exception as e:
                logger.error(
                    f"Ошибка при загрузке в векторное хранилище: {e}", exc_info=True
                )
                raise

        # Этап 5: Snapshot export (опционально)
        if args.export_snapshot:
            try:
                from tools.preprocess_book.snapshot import export_snapshot, validate_snapshot

                snapshot_output_dir = (
                    Path(args.snapshot_output_dir)
                    if args.snapshot_output_dir
                    else Path("tools/preprocess_book/_snapshot")
                )
                snapshot_max_files = args.snapshot_max_files
                if snapshot_max_files <= 0 and chapter_limit:
                    snapshot_max_files = chapter_limit

                logger.info("Этап 5: Экспорт snapshot в %s...", snapshot_output_dir)
                export_stats = export_snapshot(
                    output_dir=snapshot_output_dir,
                    book_path=book_path,
                    max_files=snapshot_max_files,
                    results_dir=RESULTS_DIR,
                    graph_nodes_dir=GRAPH_NODES_DIR,
                    graph_relations_dir=GRAPH_RELATIONS_DIR,
                    merged_graph_path=output_path,
                    expected_chapters={
                        doc.metadata["source_id"]: doc.page_content
                        for doc in (texts[:snapshot_max_files] if snapshot_max_files > 0 else texts)
                    },
                )
                logger.info("Snapshot export завершен: %s", export_stats)

                if args.snapshot_validate:
                    validation = validate_snapshot(snapshot_output_dir)
                    validation_path = snapshot_output_dir / "validation_report.json"
                    validation_path.write_text(
                        json.dumps(validation, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    logger.info(
                        "Snapshot validation status=%s report=%s",
                        validation.get("status"),
                        validation_path,
                    )
                    if validation.get("status") != "ok":
                        raise RuntimeError(f"Snapshot validation failed: {validation_path}")

                logger.info(
                    "Этап 5.1: Генерация profile_summary для merged entities (llm_type=%s, concurrency=%s)...",
                    args.llm_type or "default",
                    run_concurrency,
                )
                from tools.preprocess_book.snapshot.profile_summarizer import (
                    generate_entity_profiles,
                )

                profile_stats = asyncio.run(
                    generate_entity_profiles(
                        snapshot_dir=snapshot_output_dir,
                        llm_type=args.llm_type or "deepseek",
                        model=None,
                        concurrency=run_concurrency,
                    )
                )
                logger.info("Entity profile summaries built: %s", profile_stats)

                if not args.skip_relations_pair_summaries:
                    logger.info(
                        "Этап 5.2: Построение relations_pair_summaries.jsonl (llm_type=%s, concurrency=%s)...",
                        args.llm_type or "default",
                        run_concurrency,
                    )
                    pair_stats = build_relations_pair_summaries(
                        snapshot_dir=snapshot_output_dir,
                        output_file="relations_pair_summaries.jsonl",
                        use_llm=True,
                        llm_type=args.llm_type or "deepseek",
                        llm_model=None,
                        concurrency=run_concurrency,
                        limit_pairs=0,
                    )
                    logger.info("relations_pair_summaries built: %s", pair_stats)

            except Exception as e:
                logger.error("Ошибка при snapshot export: %s", e, exc_info=True)
                raise

        if args.load_to_vectorstore:
            _save_manifest(manifest_path, current_hashes)
            pending_path.unlink(missing_ok=True)
            logger.info("Incremental manifest saved: %s", manifest_path)
        logger.info("Обработка завершена успешно!")

    except Exception as e:
        logger.error(f"Критическая ошибка: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
