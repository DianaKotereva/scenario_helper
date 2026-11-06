"""Isolated, reproducible preprocessing run; preserves inputs and LLM traces."""
from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
import logging
import os
import runpy
from pathlib import Path
import shutil
import subprocess
import sys
import time


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


async def execute(args: argparse.Namespace) -> None:
    import tiktoken
    from tools.preprocess_book.make_graph.extraction_service import ExtractionService
    from tools.preprocess_book.make_graph.v2_verification_pipeline import VerificationPipelineV2
    from tools.preprocess_book.prompts.extract_names import ExtractNames
    from tools.preprocess_book.prompts.extract_missing_nodes import ExtractMissingNodes
    from tools.preprocess_book.prompts.extract_relations import ExtractRelations
    from tools.preprocess_book.snapshot import export_snapshot, validate_snapshot
    from tools.preprocess_book.snapshot.profile_summarizer import generate_entity_profiles
    from tools.preprocess_book.utils.llm_factory import create_llm
    from tools.preprocess_book.utils.text_loader import load_book, split_book

    run = args.run_dir
    semaphore = asyncio.Semaphore(args.concurrency)
    started = time.time()
    texts = split_book(load_book(args.book))[:args.chapters]
    write_json(run / "chapters.json", [dict(source_id=d.metadata['source_id'], text=d.page_content) for d in texts])
    encoder = tiktoken.get_encoding('cl100k_base')
    chunks = []
    for doc in texts:
        sid = doc.metadata['source_id']
        tokens = encoder.encode(doc.page_content)
        for i, offset in enumerate(range(0, len(tokens), 512)):
            chunks.append(dict(source_id=sid, chapter_id=sid, chunk_id=f'ch{sid}_{i}', text=encoder.decode(tokens[offset:offset + 512])))
    chunks_path = run / 'results/_verification_chunks/chunks_source_split_512tok.jsonl'
    if args.reuse_extraction:
        shutil.copytree(args.reuse_extraction / 'results', run / 'results', dirs_exist_ok=True)
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    chunks_path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in chunks), encoding='utf-8')
    os.environ['VERIFICATION_CHUNKS_JSONL_PATH'] = str(chunks_path)
    manifest = dict(base_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    chapters=len(texts), source_ids=[d.metadata['source_id'] for d in texts],
                    chunk_size=args.chunk_size, overlap=args.overlap, concurrency=args.concurrency,
                    summary_interval=args.summary_interval, provider='deepseek', model='deepseek-chat',
                    extraction_reused_from=str(args.reuse_extraction) if args.reuse_extraction else None,
                    prompt_sha256=hashlib.sha256(Path('tools/preprocess_book/prompts/extract_names.py').read_bytes()).hexdigest())
    write_json(run / 'manifest.json', manifest)
    prompt_file = run / 'extraction_prompt.py'
    prompt_bytes = (subprocess.check_output(['git', 'show', f'{args.prompt_ref}:tools/preprocess_book/prompts/extract_names.py'])
                    if args.prompt_ref else Path('tools/preprocess_book/prompts/extract_names.py').read_bytes())
    prompt_file.write_bytes(prompt_bytes)
    prompt_text = (
        args.names_prompt.read_text(encoding='utf-8')
        if args.names_prompt else None
    )
    if prompt_text is not None and not prompt_text.strip():
        raise ValueError('The names prompt must not be empty')
    if prompt_text is not None:
        (run / 'names_system_prompt.txt').write_text(prompt_text, encoding='utf-8')
    shutil.copy2(
        'tools/preprocess_book/prompts/extract_relations.py',
        run / 'relations_prompt.py',
    )
    manifest.update(prompt_ref=args.prompt_ref, prompt_sha256=hashlib.sha256(prompt_bytes).hexdigest())
    manifest.update(
        names_prompt_source=str(args.names_prompt) if args.names_prompt else None,
        names_prompt_override_sha256=(
            hashlib.sha256(prompt_text.encode('utf-8')).hexdigest()
            if prompt_text is not None else None
        ),
    )
    (run / 'implementation.diff').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD']))
    write_json(run / 'manifest.json', manifest)
    if not args.reuse_extraction:
        llm = create_llm(llm_type='deepseek')
        extractor_type = runpy.run_path(str(prompt_file))['ExtractNames'] if args.prompt_ref else ExtractNames
        extractor = (
            extractor_type(llm=llm, prompt_text=prompt_text)
            if prompt_text is not None else extractor_type(llm=llm)
        )
        extractor.requires_extraction_trace = True
        service = ExtractionService(
            extractor, ExtractRelations(llm=llm),
            ExtractMissingNodes(llm=llm, prompt_text=prompt_text),
        )
        service._semaphore = semaphore
        await service.extract_from_texts_async(texts, concurrency=args.concurrency)
    batches = list((run / 'results/_batch_payloads').glob('batch_*.json'))
    if len(batches) != (len(texts) + 4) // 5:
        raise RuntimeError(f'Incomplete extraction: {len(batches)} batches')
    options = {}
    if args.summary_interval:
        options['summary_interval'] = args.summary_interval
    pipeline = VerificationPipelineV2(results_dir=run / 'results', output_path=run / 'graph.pkl',
                                     logs_path=run / 'merge_decisions.jsonl', llm_type='deepseek',
                                     max_files=len(texts), judge_concurrency=args.concurrency,
                                     verification_last_n=-50, verification_snippets_top_k=3, semaphore=semaphore, **options)
    graph = await pipeline.run_async()
    write_json(run / 'graph.json', asdict(graph.nodes))
    write_json(run / 'relations.json', [dict(key=list(k), **asdict(v)) for k, v in graph.relationships.relationships.items()])
    write_json(run / 'clusters.json', {k: asdict(v) for k, v in pipeline.cluster_manager.clusters.items()})
    stats = export_snapshot(output_dir=run / 'snapshot', book_path=args.book, max_files=len(texts),
                            results_dir=run / 'results', merged_graph_path=run / 'graph.pkl')
    write_json(run / 'export_stats.json', stats)
    write_json(run / 'snapshot_validation.json', validate_snapshot(run / 'snapshot'))
    profiles = await generate_entity_profiles(snapshot_dir=run / 'snapshot', concurrency=args.concurrency)
    write_json(run / 'profile_stats.json', profiles)
    manifest.update(status='complete', elapsed_seconds=time.time() - started,
                    nodes=len(graph.nodes.nodes), relation_pairs=len(graph.relationships.relationships))
    write_json(run / 'manifest.json', manifest)
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--book', type=Path, default=Path('data/Ten-i-Plama.txt'))
    parser.add_argument('--chapters', type=int, default=30)
    parser.add_argument('--concurrency', type=int, default=200)
    parser.add_argument('--summary-interval', type=int, default=0)
    parser.add_argument('--reuse-extraction', type=Path)
    parser.add_argument('--chunk-size', type=int, default=4000)
    parser.add_argument('--overlap', type=int, default=250)
    prompt_options = parser.add_mutually_exclusive_group()
    prompt_options.add_argument(
        '--prompt-ref', help='Git revision of the extraction prompt module',
    )
    prompt_options.add_argument(
        '--names-prompt', type=Path,
        help='UTF-8 system prompt for names and missing-node extraction',
    )
    args = parser.parse_args()
    if args.names_prompt and args.reuse_extraction:
        parser.error(
            '--names-prompt cannot change already extracted data; '
            'omit --reuse-extraction'
        )
    args.run_dir = args.run_dir.resolve()
    if args.run_dir.exists():
        raise FileExistsError(f'Use a new run directory: {args.run_dir}')
    args.run_dir.mkdir(parents=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    for name, relative in [('RESULTS_DIR', 'results'), ('GRAPH_NODES_DIR', 'graph_nodes'), ('GRAPH_RELATIONS_DIR', 'graph_relations'), ('SUMMARIES_DIR', 'summaries'), ('OUTPUT_DIR', 'output'), ('PREPROCESS_LLM_TRACE_DIR', 'llm_traces')]:
        os.environ[name] = str(args.run_dir / relative)
    os.environ.update(EXTRACTION_SMALL_CHUNK_SIZE=str(args.chunk_size), EXTRACTION_SMALL_CHUNK_OVERLAP=str(args.overlap),
                      EXTRACTION_USE_SMALL_CHUNKS='true', EXTRACTION_CHAPTER_BATCH_SIZE='5',
                      PARALLEL_CONCURRENCY=str(args.concurrency))
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(args.run_dir / 'run.log', encoding='utf-8'), logging.StreamHandler()], format='%(asctime)s %(levelname)s %(name)s %(message)s')
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        with asyncio.Runner() as runner:
            runner.get_loop().set_default_executor(pool)
            runner.run(execute(args))


if __name__ == '__main__':
    main()
