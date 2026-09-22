"""Extract the chapter batches referenced by a regression rule file."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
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
    args = parser.parse_args()
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    for key, subdir in [('RESULTS_DIR', 'results'), ('GRAPH_NODES_DIR', 'graph_nodes'),
                        ('GRAPH_RELATIONS_DIR', 'graph_relations'), ('PREPROCESS_LLM_TRACE_DIR', 'llm_traces')]:
        os.environ[key] = str(run / subdir)
    os.environ.update(EXTRACTION_SMALL_CHUNK_SIZE='4000', EXTRACTION_SMALL_CHUNK_OVERLAP='250',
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
    service = ExtractionService(ExtractNames(llm=llm), ExtractRelations(llm=llm), ExtractMissingNodes(llm=llm))
    asyncio.run(service.extract_from_texts_async(selected, concurrency=args.concurrency))
    for index, (name, start, end) in enumerate(spans):
        produced = run / 'results/_batch_payloads' / f'batch_{index:03d}_{start}_{end}.json'
        expected = produced.with_name(name + '.json')
        if produced != expected:
            shutil.copy2(produced, expected)
    report = run_checks(run / 'results/_batch_payloads', rules)
    report['run_config'] = dict(chapters=len(selected), source_ids=[d.metadata['source_id'] for d in selected],
                                concurrency=args.concurrency, chunk_size=4000, overlap=250)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report['summary']), flush=True)


if __name__ == '__main__':
    main()
