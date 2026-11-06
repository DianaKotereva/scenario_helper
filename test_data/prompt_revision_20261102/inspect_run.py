"""Offline inventories and evidence cards for a preprocessing experiment."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from scripts.analyze_summary_experiment import audit


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run, args.output
    traces: dict[str, dict[str, Any]] = {}
    counts: Counter[str] = Counter()
    fingerprints: Counter[str] = Counter()
    errors, unaccounted, non_json, sources = [], [], [], []
    chunks: dict[str, str] = {}
    for path in sorted(run.glob("llm_traces/extraction/*/*/request.json")):
        request = read(path)
        response, error = path.with_name("response.json"), path.with_name("error.json")
        context = request.get("context", {})
        key = context.get("extraction_id", request["call_id"])
        kind = request["class"]
        blocks = context.get("chapter_blocks", [])
        for block in blocks:
            text = block["text"]
            chunk_key = f"{block['source_id']}:{block.get('chunk_idx', 0)}"
            chunks[chunk_key] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if error.exists():
            errors.append({"request": str(path), "error": read(error)})
        if not response.exists():
            if not error.exists():
                unaccounted.append(str(path))
            continue
        reply = read(response)
        counts[kind] += 1
        metadata = reply.get("message", {}).get("response_metadata", {})
        fingerprints[str(metadata.get("system_fingerprint"))] += 1
        try:
            json.loads(reply["raw_content"])
        except (ValueError, TypeError):
            non_json.append(str(response))
        traces[f"{key}:{kind}"] = {
            "request": str(path), "response": str(response),
            "raw_sha256": hashlib.sha256(reply["raw_content"].encode("utf-8")).hexdigest(),
        }
        parsed_path = path.with_name("parsed.json")
        if parsed_path.exists():
            parsed = read(parsed_path)
            for item in parsed.get("nodes", []) + parsed.get("relations", []):
                allowed = {b["source_id"] for b in blocks}
                for evidence in item.get("actions", []) + item.get("descriptions", []):
                    if evidence.get("source_id") not in allowed:
                        sources.append({"request": str(path), "evidence": evidence})
    inventory = {"nodes": [], "relations": []}
    for path in sorted(run.glob("results/_lineage/*.json")):
        record = read(path)
        if record["stage"] != "chunk_parsed":
            continue
        blocks = record["context"]["chapter_blocks"]
        for kind, cls in [("nodes", "ExtractNames"), ("relations", "ExtractRelations")]:
            for item in record["payload"].get(kind, []):
                ids = item.get("extraction_ids", [])
                key = ids[0].split(":")[0] if ids else record["context"]["extraction_id"]
                inventory[kind].append({
                    **item, "source_blocks": [b["source_id"] for b in blocks],
                    "chunk_idx": blocks[0].get("chunk_idx", 0),
                    "trace": traces.get(f"{key}:{cls}"), "lineage": str(path),
                })
    cases = read(args.cases)
    cards = {}
    for label, rule in cases.items():
        def selected(item: dict[str, Any], kind: str) -> bool:
            if rule.get("sources") and not set(rule["sources"]).intersection(item["source_blocks"]):
                return False
            text = (" ".join([item.get("main_name", "")] + item.get("alt_names", []))
                    if kind == "nodes" else json.dumps(item, ensure_ascii=False))
            if rule.get("name_pattern") and not re.search(rule["name_pattern"], text, re.I):
                return False
            if rule.get("text_pattern") and not re.search(rule["text_pattern"], json.dumps(item, ensure_ascii=False), re.I):
                return False
            return True
        cards[label] = {kind: [item for item in rows if selected(item, kind)] for kind, rows in inventory.items()}
    write(output / "raw_inventory.json", inventory)
    write(output / "case_cards.json", cards)
    trace_summary = {
        "responses": dict(counts), "fingerprints": dict(fingerprints),
        "errors": errors, "unaccounted": unaccounted,
        "non_strict_json": non_json, "source_mismatches": sources,
        "chunk_hashes": chunks, "raw_nodes": len(inventory["nodes"]),
        "raw_relations": len(inventory["relations"]),
        "raw_nodes_without_response_link": sum(not n["trace"] for n in inventory["nodes"]),
    }
    write(output / "trace_summary.json", trace_summary)
    if (run / "graph.json").exists():
        graph_audit = audit(run)
        write(output / "structural_audit.json", graph_audit)
        print(json.dumps(graph_audit["summary"], ensure_ascii=False))
    print(json.dumps({"responses": dict(counts), "errors": len(errors), "raw_nodes": len(inventory["nodes"])}))


if __name__ == "__main__":
    main()
