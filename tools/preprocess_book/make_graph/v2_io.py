from __future__ import annotations

import ast
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from tools.preprocess_book.storage.storage import FileManager
from tools.preprocess_book.services.extraction_coverage import MARKER, check_records, verified_packages
from tools.preprocess_book.services.strict_json import strict_object


def parse_source_id(filename: str) -> Tuple[int, ...]:
    source_id_str = filename.replace(".pkl", "")
    try:
        source_id = ast.literal_eval(source_id_str)
        if isinstance(source_id, tuple):
            return source_id
        return (int(source_id),)
    except (ValueError, SyntaxError, TypeError):
        parts = source_id_str.split("_")
        source_id = tuple(int(p) for p in parts if p.isdigit())
        if not source_id:
            raise ValueError(f"Failed to parse source_id from {filename}")
        return source_id


def sorted_result_files(results_dir: Path, max_files: int | None = None) -> List[Path]:
    files = sorted(
        [p for p in results_dir.glob("*.pkl")],
        key=lambda p: parse_source_id(p.name)[0],
    )
    if max_files and max_files > 0:
        return files[:max_files]
    return files


def _parse_batch_file_range(path: Path) -> Tuple[int, int] | None:
    match = re.match(r"batch_\d+_(\d+)_(\d+)\.json$", path.name)
    if not match:
        return None
    start = int(match.group(1))
    end = int(match.group(2))
    if end < start:
        start, end = end, start
    return start, end


def _iter_batch_files(results_dir: Path) -> List[Path]:
    batch_dir = results_dir / "_batch_payloads"
    if not batch_dir.exists():
        return []
    files = [p for p in batch_dir.glob("batch_*.json") if _parse_batch_file_range(p) is not None]
    files.sort(key=lambda p: _parse_batch_file_range(p)[0])  # type: ignore[index]
    return files


def _filter_payload_to_source_ids(
    payload: Dict[str, Any], allowed: set[int], *, full_batch: bool = False,
) -> Dict[str, Any]:
    nodes = payload.get("nodes") if isinstance(payload.get("nodes"), list) else []
    relations = payload.get("relations") if isinstance(payload.get("relations"), list) else []

    def belongs(fact: dict[str, Any]) -> bool:
        sid = fact.get("source_id")
        return (type(sid) is int and sid in allowed
                and fact.get("chapter_id", sid) == sid)

    filtered_relations: List[Dict[str, Any]] = []
    endpoint_sources: dict[str, set[int]] = {}
    for rel in relations:
        if not isinstance(rel, dict):
            continue
        descriptions = rel.get("descriptions") if isinstance(rel.get("descriptions"), list) else []
        filtered_desc = [
            d
            for d in descriptions
            if isinstance(d, dict) and belongs(d)
        ]
        if not filtered_desc:
            continue

        rel_copy = dict(rel)
        rel_copy["descriptions"] = filtered_desc
        filtered_relations.append(rel_copy)

        source_name = str(rel_copy.get("source_node_id", "")).strip()
        target_name = str(rel_copy.get("target_node_id", "")).strip()
        for name in (source_name, target_name):
            if name:
                endpoint_sources.setdefault(name, set()).update(d["source_id"] for d in filtered_desc)

    names = Counter(str(n.get("main_name", "")).strip() for n in nodes if isinstance(n, dict))
    unresolved = []
    filtered_nodes: List[Dict[str, Any]] = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        actions = node.get("actions") if isinstance(node.get("actions"), list) else []
        filtered_actions = [
            a
            for a in actions
            if isinstance(a, dict) and belongs(a)
        ]
        main_name = str(node.get("main_name", "")).strip()
        sources = {
            sid for sid in [node.get("source_id"), node.get("chapter_id"),
                            *(node.get("mention_source_ids") or [])]
            if type(sid) is int
        }
        if (type(node.get("source_id")) is int and type(node.get("chapter_id")) is int
                and node["source_id"] != node["chapter_id"]):
            sources.clear()
        explicit_binding = bool(sources)
        if not sources and not actions and names[main_name] == 1:
            sources.update(endpoint_sources.get(main_name, set()))
        unknown = not sources and not actions
        if unknown:
            unresolved.append({"name": main_name, "retained": full_batch})
        if not (filtered_actions or sources & allowed or (unknown and full_batch)):
            continue
        node_copy = dict(node)
        node_copy["mention_source_ids"] = sorted(sources & allowed)
        if not full_batch:
            # Aliases aggregated over a batch have no per-alias timestamps.
            if not explicit_binding or sources - allowed or len(filtered_actions) != len(actions):
                node_copy["alt_names"] = []
        node_copy["actions"] = filtered_actions
        filtered_nodes.append(node_copy)

    return {
        "nodes": filtered_nodes,
        "relations": filtered_relations,
        "summarization": str(payload.get("summarization", "") or "") if full_batch else "",
        "_unresolved_mentions": unresolved,
    }


def _filter_batch(
    payload: dict[str, Any], ids: tuple[int, ...], allowed: set[int],
) -> dict[str, Any]:
    # The filename proves a bare mention only for a single-source input.
    if len(ids) == 1:
        for node in payload["nodes"]:
            if (not node.get("actions") and not node.get("mention_source_ids")
                    and "source_id" not in node and "chapter_id" not in node):
                node["mention_source_ids"] = list(ids)
    return _filter_payload_to_source_ids(payload, allowed, full_batch=allowed == set(ids))


def _load_results_from_batch_payloads(results_dir: Path, max_files: int | None = None, include_empty: bool = False) -> List[dict]:
    items: List[dict] = []
    verified = verified_packages(results_dir)
    if verified is not None:
        batch_files = [results_dir / "_batch_payloads" / name for name in verified]
    else:
        batch_files = _iter_batch_files(results_dir)
        if not batch_files:
            raise FileNotFoundError(f"Missing extraction batches: {results_dir}")

    max_source_id = (max_files - 1) if (max_files and max_files > 0) else None

    for path in batch_files:
        span = _parse_batch_file_range(path)
        if span is None:
            continue
        start, end = span
        source_ids = (
            tuple(verified[path.name]["source_ids"])
            if verified is not None else tuple(range(start, end + 1))
        )
        if max_source_id is not None:
            allowed = {sid for sid in source_ids if sid <= max_source_id}
            if not allowed:
                continue
        else:
            allowed = set(source_ids)

        payload_raw = strict_object(path.read_text(encoding="utf-8"))
        for kind in ("nodes", "relations"):
            check_records(kind, payload_raw.get(kind), set(source_ids))

        payload = _filter_batch(payload_raw, source_ids, allowed)
        if not include_empty and not payload.get("nodes") and not payload.get("relations"):
            continue
        payload["_source_id"] = tuple(sorted(allowed))
        payload["_filename"] = path.name
        items.append(payload)

    return items


def load_results(
    results_dir: Path,
    max_files: int | None = None,
    prefer_batch_payloads: bool = True,
    include_empty: bool = False,
) -> List[dict]:
    if prefer_batch_payloads and (
        (results_dir / "_batch_payloads").exists() or (results_dir / MARKER).exists()
    ):
        return _load_results_from_batch_payloads(
            results_dir, max_files=max_files, include_empty=include_empty,
        )

    items: List[dict] = []
    for path in sorted_result_files(results_dir):
        ids = parse_source_id(path.name)
        allowed = {sid for sid in ids if not max_files or max_files < 0 or sid < max_files}
        if not allowed:
            continue
        payload = FileManager.load_pickle(path)
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid legacy extraction object: {path}")
        for kind in ("nodes", "relations"):
            check_records(kind, payload.get(kind), set(ids))
        payload = _filter_batch(payload, ids, allowed)
        payload["_source_id"] = tuple(sorted(allowed))
        payload["_filename"] = path.name
        items.append(payload)
    return items


def make_run_prefix() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def append_jsonl(path: Path, row: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

