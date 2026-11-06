"""Offline lineage audit of saved extraction and graph-building runs.

No model calls or graph mutations. Heuristics produce review candidates, not gold.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import runpy
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.preprocess_book.make_graph.extraction_service import ExtractionService
from tools.preprocess_book.make_graph.v2_candidate_selector import normalize_text
from tools.preprocess_book.make_graph.v2_cluster_manager import ClusterManager
from tools.preprocess_book.make_graph.v2_io import _filter_payload_to_source_ids
from tools.preprocess_book.make_graph.v2_verification_pipeline import VerificationPipelineV2


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path: Path) -> list[dict]:
    return [dict(json.loads(s), log_line=i) for i, s in
            enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if s.strip()]


def norm(value: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", value.casefold().replace("ё", "е")).split())


def names(node: dict) -> set[str]:
    return {norm(x) for x in [node.get("canonical_name", node.get("main_name", ""))]
            + node.get("alt_names", []) if x}


def audit(run: Path, output: Path, extraction_service_file: Path | None = None) -> None:
    output.mkdir(parents=True, exist_ok=True)
    clusters = read(run / "clusters.json")
    trace = lines(run / "merge_decisions.jsonl")
    active = {k: v for k, v in clusters.items() if not v["merged_into"]}

    def root(cid: str) -> str:
        while clusters[cid]["merged_into"]:
            cid = clusters[cid]["merged_into"]
        return cid

    batches: dict[tuple, dict] = {}
    clean_groups = []
    closure_nodes = []
    service_type = runpy.run_path(str(extraction_service_file))["ExtractionService"] if extraction_service_file else ExtractionService
    extractor = service_type.__new__(service_type)
    extractor.extractor = None
    extractor._save_stage = lambda *args, **kwargs: None  # Read-only replay.
    for file in sorted((run / "results/_batch_payloads").glob("*.json")):
        clean = read(file)
        append = read(run / "results/_batch_append_payloads" / (file.stem + ".append.json"))
        start, end = map(int, file.stem.split("_")[-2:])
        source = tuple(range(start, end + 1))
        batches[source] = {"clean": clean, "input": _filter_payload_to_source_ids(clean, set(source)),
                           "append": append, "file": file.stem}
        nodes = append["nodes"]
        parent = list(range(len(nodes)))

        def find(i: int) -> int:
            while parent[i] != i:
                i = parent[i]
            return i

        accepted = []
        for i, a in enumerate(nodes):
            for j in range(i + 1, len(nodes)):
                b = nodes[j]
                if extractor._should_merge_nodes_fast(a, b):
                    parent[find(j)] = find(i)
                    accepted.append({"a": i, "b": j, "names": [a["main_name"], b["main_name"]],
                                     "name_overlap": sorted(extractor._build_name_set(a) & extractor._build_name_set(b)),
                                     "action_overlap": sorted(extractor._action_keys(a) & extractor._action_keys(b), key=str)})
        groups: dict[int, list[int]] = defaultdict(list)
        for i in range(len(nodes)):
            groups[find(i)].append(i)
        for indices in groups.values():
            if len(indices) < 2:
                continue
            predicted = max(indices, key=lambda i: (len(nodes[i]["main_name"]), len(nodes[i]["actions"])))
            clean_groups.append({"batch": file.stem, "source_ids": source,
                                 "append_indices": indices,
                                 "canonical": nodes[predicted]["main_name"],
                                 "members": [nodes[i] for i in indices],
                                 "accepted_pairs": [p for p in accepted if p["a"] in indices]})
        normalized = extractor._merge_identity_alias_nodes(deepcopy(append), source)
        before_closure = {norm(n["main_name"]) for n in normalized["nodes"]}
        closure_nodes.extend({"batch": file.stem, "event_idx": i, "node": node}
                             for i, node in enumerate(clean["nodes"])
                             if norm(node["main_name"]) not in before_closure)
        try:
            replayed = extractor._normalize_result(deepcopy(append), source)
        except ValueError:
            replayed = extractor._salvage_payload(extractor._coerce_payload_schema(deepcopy(append), source))
        for field in ("nodes", "relations"):
            expected_rows = sorted(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in clean[field])
            replayed_rows = sorted(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in replayed[field])
            assert replayed_rows == expected_rows, (file.name, field, "normalization replay mismatch")

    # Replay saved decisions to inspect the *actual pre-batch* guard inputs.
    manager = ClusterManager()
    pipeline = VerificationPipelineV2.__new__(VerificationPipelineV2)
    events = [t for t in trace if t["stage"] == "per_event"]
    enriched = []
    for source, batch in batches.items():
        pending = []
        for t in [e for e in events if tuple(e["source_id"]) == source]:
            raw = batch["input"]["nodes"][t["event_idx"]]
            assert raw["main_name"] == t["main_name"], (batch["file"], t["event_idx"])
            event = pipeline._build_event(source, t["event_idx"], raw)
            detail = deepcopy(t)
            detail["final_cluster"] = root(t["assigned_cluster_id"])
            detail["batch"] = batch["file"]
            detail["raw_node"] = raw
            for jt in detail["judge_traces"]:
                cid = jt["candidate_cluster_id"]
                jt["anchor_guard"] = pipeline._passes_non_identical_event_anchor_guard(event, manager.clusters[cid])
                jt["final_candidate_cluster"] = root(cid)
            enriched.append(detail)
            pending.append((t, event))
        for t, event in pending:
            if t["action"] == "create":
                assert manager.create_cluster(event) == t["assigned_cluster_id"]
            else:
                manager.attach_event(t["assigned_cluster_id"], event)
    repairs = []
    for t in trace:
        if t["stage"] == "repair_merge":
            row = deepcopy(t)
            row["target_before"] = asdict(manager.clusters[manager.resolve_cluster_id(t["target"])])
            row["donor_before"] = asdict(manager.clusters[manager.resolve_cluster_id(t["donor"])])
            row["final_cluster"] = root(t["target"])
            repairs.append(row)
            manager.merge_clusters(t["target"], t["donor"])
    for cid, cluster in manager.clusters.items():
        saved = clusters[cid]
        assert cluster.merged_into == saved["merged_into"], cid
        assert cluster.canonical_name == saved["canonical_name"], cid
        assert cluster.alt_names == saved["alt_names"], (cid, cluster.alt_names, saved["alt_names"])
        assert len(cluster.actions) == len(saved["actions"]), cid

    # Broad candidate registry includes role collisions and homonyms deliberately.
    pairs = []
    ids = sorted(active)
    for i, a in enumerate(ids):
        na = names(active[a])
        for b in ids[i + 1:]:
            nb = names(active[b])
            common = na & nb
            fuzzy = SequenceMatcher(None, norm(active[a]["canonical_name"]), norm(active[b]["canonical_name"])).ratio()
            if common or fuzzy >= 0.82:
                pairs.append({"a": a, "b": b, "names": [active[a]["canonical_name"], active[b]["canonical_name"]],
                              "common": sorted(common), "fuzzy": round(fuzzy, 4),
                              "class_equal": active[a]["classification"] == active[b]["classification"]})

    prompts = []
    damaged_trace_lines = []
    llm_rows = []
    for number, raw_line in enumerate((run / "llm_traces/llm_calls.jsonl").read_bytes().splitlines(), 1):
        if not raw_line.strip():
            continue
        try:
            llm_rows.append(dict(json.loads(raw_line.decode("utf-8")), log_line=number))
        except (UnicodeDecodeError, ValueError):
            damaged_trace_lines.append(number)
    for t in llm_rows:
        if t.get("class") != "Verification":
            continue
        for role, message in t["input"].get("messages", []):
            if role != "user":
                continue
            try:
                p = json.loads(message)
            except (TypeError, ValueError):
                continue
            new = p.get("new_entity", {})
            actions = new.get("actions", [])
            embedded = sorted({int(x) for a in actions for x in re.findall(r"source_id=(\d+)", a.get("description", ""))})
            actual = sorted({a["source_id"] for a in actions if isinstance(a.get("source_id"), int)})
            prompts.append({"log_line": t["log_line"], "existing": p.get("existing_entity", {}).get("main_name"),
                            "new": new.get("main_name"), "declared_sources": actual, "embedded_sources": embedded,
                            "mismatch": bool(embedded and set(embedded) - set(actual)),
                            "new_snippet_ids": [s.get("big_chunk_id") for s in new.get("snippets", [])]})

    relations = []
    for source, batch in batches.items():
        for index, rel in enumerate(batch["input"]["relations"]):
            hint = {a["source_id"] for a in rel["descriptions"] if isinstance(a.get("source_id"), int)}
            ends = {}
            for side in ("source", "target"):
                name = rel[f"{side}_node_id"]
                candidate_ids = manager.candidate_cluster_ids_for_name(name)
                ranked = []
                for cid in candidate_ids:
                    c = manager.clusters[cid]
                    ranked.append({"cluster": cid, "name": c.canonical_name, "classification": c.classification,
                                   "score": [len(manager.cluster_source_ids(cid) & hint),
                                             int(normalize_text(c.canonical_name) == normalize_text(name)),
                                             len(c.event_ids)]})
                ranked.sort(key=lambda x: x["score"], reverse=True)
                resolved = ranked[0] if ranked and (len(ranked) == 1 or ranked[0]["score"] != ranked[1]["score"]) else None
                expected = extractor._classification_from_endpoint_type(rel.get(f"{side}_node_type"))
                ends[side] = {"original": name, "declared_class": expected, "candidates": ranked,
                              "resolved": resolved, "class_mismatch": bool(resolved and resolved["classification"] != expected)}
            relations.append({"batch": batch["file"], "relation_idx": index, "raw": rel, "endpoints": ends})

    stats = {"run": run.name, "active_clusters": len(active), "events": len(events),
             "clean_normalization_replay_matches": True,
             "clean_union_groups": len(clean_groups),
             "clean_union_node_reduction": sum(len(g["members"]) - 1 for g in clean_groups),
             "closure_added_nodes": len(closure_nodes),
             "loader_removed_nodes": sum(len(b["clean"]["nodes"]) - len(b["input"]["nodes"]) for b in batches.values()),
             "loader_removed_relations": sum(len(b["clean"]["relations"]) - len(b["input"]["relations"]) for b in batches.values()),
             "pair_candidates": len(pairs), "repair_merges": len(repairs),
             "event_decisions": dict(Counter(t["decision_reason"] for t in events)),
             "repair_skip_reasons": dict(Counter(t.get("skip_reason") for t in trace if t["stage"] == "repair_candidate" and t["skip"])),
             "create_with_positive_judge": sum(t["action"] == "create" and any(j["is_same"] for j in t["judge_traces"]) for t in enriched),
             "positive_judge_anchor_blocked": sum(j["is_same"] and not j["anchor_guard"] for t in enriched for j in t["judge_traces"]),
             "verification_prompts": len(prompts), "new_evidence_source_mismatch_prompts": sum(p["mismatch"] for p in prompts),
             "damaged_llm_trace_line_numbers": damaged_trace_lines,
             "input_relation_rows": len(relations),
             "relation_rows_with_ambiguous_names": sum(any(len(e["candidates"]) > 1 for e in r["endpoints"].values()) for r in relations),
             "relation_rows_with_class_mismatch": sum(any(e["class_mismatch"] for e in r["endpoints"].values()) for r in relations)}
    for filename, data in [("statistics.json", stats), ("clean_unions.json", clean_groups),
                           ("events.json", enriched), ("repairs.json", repairs),
                           ("pair_candidates.json", pairs), ("prompt_sources.json", prompts),
                           ("closure_nodes.json", closure_nodes), ("relations.json", relations)]:
        (output / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extraction-service-file", type=Path)
    args = parser.parse_args()
    audit(args.run, args.output, args.extraction_service_file)
