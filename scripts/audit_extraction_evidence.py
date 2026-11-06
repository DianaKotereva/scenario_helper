"""Check raw-response coverage and the extraction-to-graph evidence chain offline."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from langchain_text_splitters import RecursiveCharacterTextSplitter


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def audit(run: Path) -> dict[str, Any]:
    manifest = read(run / "manifest.json")
    chapters = {row["source_id"]: row["text"] for row in read(run / "chapters.json")}
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " "],
        chunk_size=manifest["chunk_size"], chunk_overlap=manifest["overlap"],
    )
    expected = {(sid, i): text.strip() for sid, chapter in chapters.items()
                for i, text in enumerate(splitter.split_text(chapter.strip()))}
    seen: dict[tuple, set[str]] = defaultdict(set)
    errors, missing, mismatches = [], [], []
    for path in (run / "llm_traces/extraction").glob("*/*/request.json"):
        request = read(path)
        response = path.with_name("response.json")
        error = path.with_name("error.json")
        context = request.get("context", {})
        blocks = context.get("chapter_blocks", [])
        if not response.exists() and not error.exists():
            missing.append(str(path))
        if error.exists():
            errors.append({"request": str(path), "error": read(error)})
        if response.exists():
            for block in blocks:
                key = block["source_id"], block.get("chunk_idx", 0)
                if expected.get(key) != block["text"]:
                    mismatches.append({"request": str(path), "kind": "input_text", "chunk": key})
                seen[key].add(request["class"])
            if path.with_name("parsed.json").exists():
                parsed = read(path.with_name("parsed.json"))
                if isinstance(parsed, dict):
                    allowed = {b["source_id"] for b in blocks}
                    for item in parsed.get("nodes", []) + parsed.get("relations", []):
                        for evidence in item.get("actions", []) + item.get("descriptions", []):
                            if isinstance(evidence, dict) and evidence.get("source_id") not in allowed:
                                mismatches.append({"request": str(path), "kind": "model_evidence_source", "evidence": evidence})
    absent = [{"source_id": key[0], "chunk_idx": key[1], "stage": name}
              for key in expected for name in ("ExtractNames", "ExtractRelations") if name not in seen[key]]
    stages = []
    raw_ids: set[str] = set()
    for path in (run / "results/_lineage").glob("*.json"):
        row = read(path)
        stages.append(row["stage"])
        if row["stage"] == "chunk_parsed":
            raw_ids.update(item_id for item in row["payload"].get("nodes", []) for item_id in item.get("extraction_ids", []))
            allowed = {block["source_id"] for block in row["context"]["chapter_blocks"]}
            for item in row["payload"].get("nodes", []) + row["payload"].get("relations", []):
                for evidence in item.get("actions", []) + item.get("descriptions", []):
                    if isinstance(evidence, dict) and evidence.get("source_id") not in allowed:
                        mismatches.append({"lineage_file": str(path), "kind": "chunk_evidence_source", "evidence": evidence})
    clean_ids = {item_id for path in (run / "results/_batch_payloads").glob("*.json")
                 for node in read(path)["nodes"] for item_id in node.get("extraction_ids", [])}
    log = [json.loads(line) for line in (run / "merge_decisions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assignments = {item_id: row["assigned_cluster_id"] for row in log if row["stage"] == "per_event"
                   for item_id in row.get("extraction_ids", [])}
    chunks_index = {row["chunk_id"]: row["source_id"] for row in (
        json.loads(line) for line in (run / "results/_verification_chunks/chunks_source_split_512tok.jsonl").read_text(encoding="utf-8").splitlines()
    )}
    judge_errors, action_count, snippet_count = [], 0, 0
    for number, line in enumerate((run / "llm_traces/llm_calls.jsonl").read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        if row["class"] != "Verification":
            continue
        payload = json.loads(row["input"]["messages"][0][1])
        for side in ("existing_entity", "new_entity"):
            for action in payload[side]["actions"]:
                action_count += 1
                for chunk_id in action.get("big_chunk_ids", []):
                    snippet_count += 1
                    if chunks_index.get(chunk_id) != action.get("source_id"):
                        judge_errors.append({"line": number, "side": side, "action": action, "chunk_id": chunk_id})
    return {"run": run.name, "expected_chunks": len(expected), "recorded_chunks": len(seen),
            "missing_extraction_stages": absent, "unaccounted_requests": missing,
            "transport_errors": errors, "source_mismatches": mismatches,
            "stage_counts": dict(Counter(stages)), "raw_node_ids": len(raw_ids), "clean_node_ids": len(clean_ids),
            "assigned_node_ids": len(assignments), "raw_ids_removed_by_validation": sorted(raw_ids - clean_ids),
            "clean_ids_without_graph_assignment": sorted(clean_ids - assignments.keys()),
            "judge_actions_checked": action_count, "action_snippet_links_checked": snippet_count,
            "wrong_chapter_snippet_links": judge_errors,
            "assignments": assignments}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: len(v) if isinstance(v, (list, dict)) else v for k, v in report.items()}))
