"""Replay historical early aggregation on identical saved chunk extractions."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    implementation = args.output / "historical_extraction_service.py"
    implementation.write_bytes(subprocess.check_output([
        "git", "show", f"{args.revision}:tools/preprocess_book/make_graph/extraction_service.py",
    ]))
    service_type = runpy.run_path(str(implementation))["ExtractionService"]
    service = service_type(None, object())
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for path in (args.run / "results/_lineage").glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row["stage"] == "chunk_parsed":
            groups[tuple(row["context"]["source_ids"])].append(row)
    if not groups:
        raise ValueError("No saved chunk extractions")
    results = args.output / "results"
    (results / "_batch_append_payloads").mkdir(parents=True)
    (results / "_batch_payloads").mkdir()
    stats = []
    for index, (sources, chunks) in enumerate(sorted(groups.items())):
        chunks.sort(key=lambda row: (
            row["context"]["chapter_blocks"][0]["source_id"],
            row["context"]["chapter_blocks"][0].get("chunk_idx", 0),
        ))
        appended = {"nodes": [], "relations": [], "summarization": ""}
        for chunk in chunks:
            appended = service._append_extraction_payloads(appended, chunk["payload"])
        appended = service._coerce_payload_schema(appended, sources)
        try:
            clean = service._normalize_result(appended, sources)
        except ValueError:
            clean = service._salvage_payload(service._coerce_payload_schema(appended, sources))
        name = f"batch_{index:03d}_{sources[0]}_{sources[-1]}"
        for folder, suffix, data in [("_batch_append_payloads", ".append.json", appended),
                                     ("_batch_payloads", ".json", clean)]:
            (results / folder / (name + suffix)).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        stats.append({"batch": name, "raw_nodes": sum(len(c["payload"]["nodes"]) for c in chunks),
                      "append_nodes": len(appended["nodes"]), "clean_nodes": len(clean["nodes"])})
    shutil.copy2(args.run / "chapters.json", args.output / "chapters.json")
    (args.output / "replay.json").write_text(json.dumps({
        "source_run": str(args.run), "revision": args.revision, "llm_calls": 0, "batches": stats,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
