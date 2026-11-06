"""Extract the chapter batches referenced by a regression rule file."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import runpy
import subprocess
import hashlib
from pathlib import Path
import shutil
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--rules', type=Path, default=Path('validation/extraction_prompt_checks.yaml'))
    parser.add_argument('--book', type=Path, default=Path('data/Ten-i-Plama.txt'))
    parser.add_argument('--concurrency', type=int, default=200)
    parser.add_argument('--chunk-size', type=int, default=4000)
    parser.add_argument('--overlap', type=int, default=250)
    prompt_options = parser.add_mutually_exclusive_group()
    prompt_options.add_argument('--prompt-ref')
    prompt_options.add_argument(
        '--names-prompt', type=Path,
        help='UTF-8 system prompt for names and missing-node extraction',
    )
    args = parser.parse_args()
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    for key, subdir in [('RESULTS_DIR', 'results'), ('GRAPH_NODES_DIR', 'graph_nodes'),
                        ('GRAPH_RELATIONS_DIR', 'graph_relations'), ('PREPROCESS_LLM_TRACE_DIR', 'llm_traces')]:
        os.environ[key] = str(run / subdir)
    os.environ.update(EXTRACTION_SMALL_CHUNK_SIZE=str(args.chunk_size), EXTRACTION_SMALL_CHUNK_OVERLAP=str(args.overlap),
                      EXTRACTION_USE_SMALL_CHUNKS='true', EXTRACTION_CHAPTER_BATCH_SIZE='5')
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(run / 'run.log', encoding='utf-8')])
    from scripts.check_extraction_prompt_rules import load_rules, run_checks
    from tools.preprocess_book.make_graph.extraction_service import ExtractionService
    from tools.preprocess_book.prompts.extract_names import ExtractNames
    from tools.preprocess_book.prompts.extract_relations import ExtractRelations
    from tools.preprocess_book.prompts.extract_missing_nodes import ExtractMissingNodes
    from tools.preprocess_book.utils.llm_factory import create_llm
    from tools.preprocess_book.utils.text_loader import load_book, split_book
    rules = load_rules(args.rules)
    names = sorted({c['batch'] for c in rules['checks']}, key=lambda n: int(n.split('_')[-2]))
    spans = [(name, int(name.split('_')[-2]), int(name.split('_')[-1])) for name in names]
    chapters = split_book(load_book(args.book))
    selected = []
    for _, start, end in spans:
        if end >= len(chapters) or end - start != 4:
            raise ValueError('Rule batches must reference existing five-chapter ranges')
        selected.extend(chapters[start:end + 1])
    (run / 'chapters.json').write_text(json.dumps([dict(source_id=d.metadata['source_id'], text=d.page_content) for d in selected], ensure_ascii=False, indent=2), encoding='utf-8')
    shutil.copy2(args.rules, run / 'rules.yaml')
    llm = create_llm(llm_type='deepseek')
    prompt_file = run / 'extraction_prompt.py'
    prompt_file.write_bytes(subprocess.check_output(['git', 'show', f'{args.prompt_ref}:tools/preprocess_book/prompts/extract_names.py']) if args.prompt_ref else Path('tools/preprocess_book/prompts/extract_names.py').read_bytes())
    extractor_type = runpy.run_path(str(prompt_file))['ExtractNames'] if args.prompt_ref else ExtractNames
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
    extractor = (
        extractor_type(llm=llm, prompt_text=prompt_text)
        if prompt_text is not None else extractor_type(llm=llm)
    )
    service = ExtractionService(
        extractor, ExtractRelations(llm=llm),
        ExtractMissingNodes(llm=llm, prompt_text=prompt_text),
    )
    asyncio.run(service.extract_from_texts_async(selected, concurrency=args.concurrency))
    for index, (name, start, end) in enumerate(spans):
        produced = run / 'results/_batch_payloads' / f'batch_{index:03d}_{start}_{end}.json'
        expected = produced.with_name(name + '.json')
        if produced != expected:
            shutil.copy2(produced, expected)
    report = run_checks(run / 'results/_batch_payloads', rules)
    report['run_config'] = dict(
        chapters=len(selected),
        source_ids=[d.metadata['source_id'] for d in selected],
        concurrency=args.concurrency,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        prompt_ref=args.prompt_ref,
        prompt_sha256=hashlib.sha256(prompt_file.read_bytes()).hexdigest(),
        names_prompt_source=str(args.names_prompt) if args.names_prompt else None,
        names_prompt_override_sha256=(
            hashlib.sha256(prompt_text.encode('utf-8')).hexdigest()
            if prompt_text is not None else None
        ),
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report['summary']), flush=True)


if __name__ == '__main__':
    main()
