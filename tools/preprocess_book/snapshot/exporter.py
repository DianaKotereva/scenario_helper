"""Snapshot exporter for chapters/chunks/entities/relations/index."""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
import re
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from tools.preprocess_book.utils.text_loader import load_book, split_book

from .schema import (
    ActionByChapter,
    ChapterRecord,
    ChunkRecord,
    EntityChapterIndexRecord,
    EntityRecord,
    RelationRecord,
    SNAPSHOT_FILENAMES,
)

logger = logging.getLogger(__name__)


def _stable_id(prefix: str, payload: Dict[str, Any]) -> str:
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha1(body.encode("utf-8")).hexdigest()
    return f"{prefix}:{digest}"


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _strip_cluster_suffix(name: str) -> str:
    """Remove technical cluster suffixes like '__c000123' from entity labels."""
    return re.sub(r"__c\d+$", "", (name or "").strip())


def _normalize_name_key(name: str) -> str:
    return _normalize_whitespace(name).lower()


def _to_jsonable(obj: Any) -> Any:
    if is_dataclass(obj):
        data = asdict(obj)
        return _to_jsonable(data)
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, tuple):
        return [_to_jsonable(v) for v in obj]
    return obj


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    count = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(_to_jsonable(row), ensure_ascii=False))
            f.write("\n")
            count += 1
    return count


def _iter_numeric_pickles(directory: Path, max_files: int = 0) -> List[Tuple[int, Path]]:
    if not directory.exists():
        return []
    records: List[Tuple[int, Path]] = []
    for fp in directory.glob("*.pkl"):
        stem = fp.stem
        if stem.isdigit():
            records.append((int(stem), fp))
    records.sort(key=lambda x: x[0])
    if max_files > 0:
        records = records[:max_files]
    return records


def _split_book_to_parts(book_path: Path) -> List[str]:
    # Use the same splitter as extraction pipeline (split_book with default settings).
    # This keeps chapter_id/source_id fully aligned with extraction.
    text = load_book(book_path)
    docs = split_book(text)
    parts = [str(doc.page_content or "").strip() for doc in docs if str(doc.page_content or "").strip()]
    return parts


def _build_chapters(book_path: Path, chapter_ids: Sequence[int]) -> List[ChapterRecord]:
    parts = _split_book_to_parts(book_path)
    chapters: List[ChapterRecord] = []
    for chapter_id in sorted(set(chapter_ids)):
        if chapter_id < 0:
            continue
        if chapter_id >= len(parts):
            logger.warning("Chapter %s is out of range for book split (%s parts)", chapter_id, len(parts))
            continue
        text = parts[chapter_id].strip()
        first_line = text.splitlines()[0].strip() if text else f"Chapter {chapter_id}"
        title = _normalize_whitespace(first_line)[:300]
        chapters.append(
            ChapterRecord(
                chapter_id=chapter_id,
                title=title,
                text=text,
                source_id=chapter_id,
            )
        )
    return chapters


def _chunk_chapter(chapter: ChapterRecord, chunk_size: int, chunk_overlap: int) -> List[ChunkRecord]:
    text = chapter.text
    if not text:
        return []
    chunks: List[ChunkRecord] = []
    start = 0
    idx = 0
    overlap = max(0, min(chunk_overlap, max(0, chunk_size - 1)))
    while start < len(text):
        end = min(len(text), start + chunk_size)
        snippet = text[start:end].strip()
        if snippet:
            chunk_id = f"ch{chapter.chapter_id}_{idx}"
            chunks.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    text=snippet,
                    source_id=chapter.source_id,
                    chapter_id=chapter.chapter_id,
                    start=start,
                    end=end,
                    metadata={"chunk_index": idx, "title": chapter.title},
                )
            )
            idx += 1
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def _build_chunks(chapters: Sequence[ChapterRecord], chunk_size: int, chunk_overlap: int) -> List[ChunkRecord]:
    rows: List[ChunkRecord] = []
    for chapter in chapters:
        rows.extend(_chunk_chapter(chapter, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return rows


def _chunk_sort_key(chunk_id: str, metadata: Dict[str, Any]) -> Tuple[int, str]:
    idx = metadata.get("chunk_index")
    if isinstance(idx, int):
        return (idx, str(chunk_id))
    m = re.match(r"^ch_?(\d+)_(\d+)$", str(chunk_id or "").strip())
    if m:
        return (int(m.group(2)), str(chunk_id))
    return (10**9, str(chunk_id))


def _build_chunks_from_verification_file(
    *,
    verification_chunks_path: Path,
    chapter_ids: Sequence[int],
    chapter_title_by_id: Dict[int, str],
) -> List[ChunkRecord]:
    if not verification_chunks_path.exists():
        return []

    allowed = set(int(v) for v in chapter_ids)
    by_chapter: Dict[int, List[Dict[str, Any]]] = {}
    with verification_chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            sid = row.get("source_id")
            cid = row.get("chapter_id", sid)
            text = str(row.get("text", "") or "")
            chunk_id = str(row.get("chunk_id", "") or "")
            if not isinstance(sid, int) or not isinstance(cid, int):
                continue
            if cid not in allowed:
                continue
            if not text or not chunk_id:
                continue
            metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            by_chapter.setdefault(cid, []).append(
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    "source_id": sid,
                    "chapter_id": cid,
                    "metadata": metadata,
                }
            )

    chunks: List[ChunkRecord] = []
    for cid in sorted(by_chapter.keys()):
        rows = sorted(
            by_chapter[cid],
            key=lambda r: _chunk_sort_key(r["chunk_id"], r.get("metadata") or {}),
        )
        for row in rows:
            text = str(row["text"])
            md = dict(row.get("metadata") or {})
            md.setdefault("title", chapter_title_by_id.get(cid, f"Chapter {cid}"))
            md.setdefault("origin", "verification_chunks")
            chunks.append(
                ChunkRecord(
                    chunk_id=str(row["chunk_id"]),
                    text=text,
                    source_id=int(row["source_id"]),
                    chapter_id=int(cid),
                    start=-1,
                    end=-1,
                    metadata=md,
                )
            )
    return chunks


def _normalize_actions_from_raw(raw_actions: Any, default_source_id: int) -> List[str]:
    if isinstance(raw_actions, list):
        normalized: List[str] = []
        for item in raw_actions:
            if isinstance(item, str):
                text = _normalize_whitespace(item)
                if text:
                    normalized.append(text)
                continue
            if isinstance(item, dict):
                sid = item.get("source_id", default_source_id)
                cid = item.get("chapter_id", sid)
                desc = _normalize_whitespace(str(item.get("description", "")))
                quotes = item.get("quotes") if isinstance(item.get("quotes"), list) else []
                quotes_clean = [_normalize_whitespace(str(q)) for q in quotes if _normalize_whitespace(str(q))]
                if not desc:
                    continue
                if quotes_clean:
                    normalized.append(
                        f"[source_id={sid} chapter_id={cid}] {desc} | quotes: {' | '.join(quotes_clean)}"
                    )
                else:
                    normalized.append(f"[source_id={sid} chapter_id={cid}] {desc}")
        return normalized

    text = _normalize_whitespace(str(raw_actions))
    return [text] if text else []


def _normalize_relation_rows_from_raw(rel: Dict[str, Any], default_source_id: int) -> List[Dict[str, Any]]:
    source = str(rel.get("source_node_id", "")).strip()
    target = str(rel.get("target_node_id", "")).strip()
    if not source or not target:
        return []

    relation_type = str(rel.get("type", "")).strip()
    descriptions = rel.get("descriptions")
    if descriptions is None and rel.get("description") is not None:
        descriptions = rel.get("description")

    rows: List[Dict[str, Any]] = []
    if isinstance(descriptions, str):
        description = _normalize_whitespace(descriptions)
        rows.append(
            {
                "source": source,
                "target": target,
                "type": relation_type,
                "description": description,
                "chapter_id": default_source_id,
                "source_id": default_source_id,
            }
        )
        return rows

    if isinstance(descriptions, list):
        for item in descriptions:
            if isinstance(item, str):
                text = _normalize_whitespace(item)
                if text:
                    rows.append(
                        {
                            "source": source,
                            "target": target,
                            "type": relation_type,
                            "description": text,
                            "chapter_id": default_source_id,
                            "source_id": default_source_id,
                        }
                    )
                continue
            if not isinstance(item, dict):
                continue
            sid = item.get("source_id", default_source_id)
            cid = item.get("chapter_id", sid)
            desc = _normalize_whitespace(str(item.get("description", "")))
            quotes = item.get("quotes") if isinstance(item.get("quotes"), list) else []
            quotes_clean = [_normalize_whitespace(str(q)) for q in quotes if _normalize_whitespace(str(q))]
            if not desc:
                continue
            if quotes_clean:
                desc = f"{desc} | quotes: {' | '.join(quotes_clean)}"
            rows.append(
                {
                    "source": source,
                    "target": target,
                    "type": relation_type,
                    "description": desc,
                    "chapter_id": int(cid) if isinstance(cid, int) else default_source_id,
                    "source_id": int(sid) if isinstance(sid, int) else default_source_id,
                }
            )
        return rows

    return rows


def _extract_raw_from_results(results_dir: Path, max_files: int) -> Tuple[List[EntityRecord], List[RelationRecord], List[int]]:
    entities: List[EntityRecord] = []
    relations: List[RelationRecord] = []
    chapter_ids: List[int] = []

    from tools.preprocess_book.make_graph.v2_io import (
        _filter_payload_to_source_ids, load_results,
    )
    from tools.preprocess_book.services.extraction_coverage import MARKER

    batch_mode = (results_dir / "_batch_payloads").exists() or (results_dir / MARKER).exists()

    def records() -> Iterable[tuple[int, Dict[str, Any]]]:
        if not batch_mode:
            for chapter_id, fp in _iter_numeric_pickles(results_dir, max_files=max_files):
                with fp.open("rb") as stream:
                    data = pickle.load(stream)
                if not isinstance(data, dict):
                    raise ValueError(f"Invalid legacy extraction object: {fp}")
                yield chapter_id, data
            return
        for data in load_results(results_dir, max_files=max_files, include_empty=True):
            for chapter_id in data["_source_id"]:
                # Preserve the source of each raw record. A multi-source legacy
                # mention with no binding must never receive an inferred date.
                yield chapter_id, _filter_payload_to_source_ids(data, {chapter_id})

    for chapter_id, data in records():
        chapter_ids.append(chapter_id)
        for index, node in enumerate(data.get("nodes", [])):
            main_name = str(node.get("main_name", "")).strip()
            if not main_name:
                continue
            alt_names = [str(v).strip() for v in node.get("alt_names", []) if str(v).strip()]
            actions = _normalize_actions_from_raw(node.get("actions"), chapter_id)
            payload = {"chapter_id": chapter_id, "main_name": main_name, "classification": node.get("classification", "")}
            if batch_mode:
                payload["row"] = index
            entity_id = _stable_id("raw_ent", payload)
            entities.append(
                EntityRecord(
                    entity_id=entity_id,
                    main_name=main_name,
                    alt_names=alt_names,
                    classification=str(node.get("classification", "")),
                    actions=actions,
                    chapter_id=chapter_id,
                    source_id=chapter_id,
                    record_type="raw",
                    metadata={"origin": "batch" if batch_mode else "results",
                              "extraction_ids": node.get("extraction_ids", [])},
                )
            )

        for rel in data.get("relations", []):
            for rel_row in _normalize_relation_rows_from_raw(rel, chapter_id):
                payload = {
                    "chapter_id": rel_row["chapter_id"],
                    "source": rel_row["source"],
                    "target": rel_row["target"],
                    "type": rel_row["type"],
                    "description": rel_row["description"],
                }
                relations.append(
                    RelationRecord(
                        relation_id=_stable_id("raw_rel", payload),
                        source_entity=rel_row["source"],
                        target_entity=rel_row["target"],
                        type=rel_row["type"],
                        description=rel_row["description"],
                        chapter_id=rel_row["chapter_id"],
                        source_id=rel_row["source_id"],
                        record_type="raw",
                        metadata={"origin": "batch" if batch_mode else "results",
                                  "extraction_ids": rel.get("extraction_ids", [])},
                    )
                )
    return entities, relations, chapter_ids


def _extract_raw_from_graph_pickles(
    graph_nodes_dir: Path, graph_relations_dir: Path, max_files: int
) -> Tuple[List[EntityRecord], List[RelationRecord], List[int]]:
    entities: List[EntityRecord] = []
    relations: List[RelationRecord] = []
    chapter_ids: List[int] = []

    node_files = _iter_numeric_pickles(graph_nodes_dir, max_files=max_files)
    rel_files = {sid: fp for sid, fp in _iter_numeric_pickles(graph_relations_dir, max_files=max_files)}

    for chapter_id, node_fp in node_files:
        chapter_ids.append(chapter_id)
        chapter_nodes = pickle.load(node_fp.open("rb"))
        for node in chapter_nodes.nodes.values():
            actions = [_normalize_whitespace(a.action) for a in getattr(node, "actions", []) if _normalize_whitespace(a.action)]
            payload = {"chapter_id": chapter_id, "main_name": node.main_name, "classification": node.classification}
            entities.append(
                EntityRecord(
                    entity_id=_stable_id("raw_ent", payload),
                    main_name=node.main_name,
                    alt_names=list(node.alt_names or []),
                    classification=node.classification,
                    actions=actions,
                    chapter_id=chapter_id,
                    source_id=chapter_id,
                    record_type="raw",
                    metadata={"origin": "graph_nodes"},
                )
            )

        rel_fp = rel_files.get(chapter_id)
        if not rel_fp:
            continue
        chapter_relations = pickle.load(rel_fp.open("rb"))
        for edge in chapter_relations.relationships.values():
            source = edge.object_1
            target = edge.object_2
            for desc in edge.description:
                source_ids = [int(v) for v in (desc.source_id or ()) if isinstance(v, int)]
                chapter_ref = source_ids[0] if source_ids else chapter_id
                payload = {
                    "chapter_id": chapter_ref,
                    "source": source,
                    "target": target,
                    "type": desc.type,
                    "description": desc.description,
                }
                relations.append(
                    RelationRecord(
                        relation_id=_stable_id("raw_rel", payload),
                        source_entity=source,
                        target_entity=target,
                        type=desc.type,
                        description=_normalize_whitespace(desc.description),
                        chapter_id=chapter_ref,
                        source_id=chapter_ref,
                        record_type="raw",
                        metadata={"origin": "graph_relations", "source_ids": source_ids},
                    )
                )

    return entities, relations, chapter_ids


def _extract_merged_entities_and_relations(
    merged_graph_path: Optional[Path],
) -> Tuple[List[EntityRecord], List[RelationRecord], List[EntityChapterIndexRecord]]:
    if not merged_graph_path or not merged_graph_path.exists():
        return [], [], []

    merged_graph = pickle.load(merged_graph_path.open("rb"))
    entities: List[EntityRecord] = []
    relations: List[RelationRecord] = []
    entity_index: List[EntityChapterIndexRecord] = []
    alias_to_main: Dict[str, str] = {}

    # Older pickles may have no mention field. A relation with an unambiguous
    # endpoint is evidence of presence, never of an individual action.
    owners: dict[str, set[str]] = {}
    for key, node in merged_graph.nodes.nodes.items():
        for name in (key, node.main_name, *(node.alt_names or [])):
            owners.setdefault(_normalize_name_key(name), set()).add(key)
    endpoint_ids: dict[str, set[int]] = {}
    for edge in merged_graph.relationships.relationships.values():
        for endpoint in (edge.object_1, edge.object_2):
            matches = owners.get(_normalize_name_key(endpoint), set())
            if len(matches) == 1:
                endpoint_ids.setdefault(next(iter(matches)), set()).update(
                    sid for d in edge.description for sid in (d.source_id or ())
                    if type(sid) is int
                )

    for key, node in merged_graph.nodes.nodes.items():
        main_name = _strip_cluster_suffix(node.main_name)
        per_chapter: Dict[int, List[str]] = {}
        for action in node.actions or []:
            action_text = _normalize_whitespace(getattr(action, "action", ""))
            if not action_text:
                continue
            source_ids = [int(v) for v in (getattr(action, "source_id", ()) or ()) if isinstance(v, int)]
            if not source_ids:
                continue
            for chapter_id in source_ids:
                per_chapter.setdefault(chapter_id, []).append(action_text)

        mention_ids = set(getattr(node, "mention_source_ids", []) or [])
        mention_ids.update(endpoint_ids.get(key, set()))
        chapter_ids = sorted(set(per_chapter) | mention_ids)
        actions_by_chapter = [
            ActionByChapter(
                chapter_id=chapter_id,
                summary=_normalize_whitespace(" ".join(per_chapter[chapter_id])),
                evidence_refs=[{"source_id": chapter_id}],
            )
            for chapter_id in sorted(per_chapter)
        ]
        mentions_count = sum(len(v) for v in per_chapter.values()) + len(mention_ids - per_chapter.keys())
        entity_payload = {
            "main_name": main_name,
            "classification": node.classification,
            "chapter_ids": chapter_ids,
            "alt_names": sorted(_strip_cluster_suffix(v) for v in (node.alt_names or []) if str(v).strip()),
        }
        if getattr(node, "cluster_id", None):
            entity_payload["cluster_id"] = node.cluster_id
        entity_id = _stable_id("merged_ent", entity_payload)
        alt_names = sorted(
            {
                _strip_cluster_suffix(str(v).strip())
                for v in (node.alt_names or [])
                if _strip_cluster_suffix(str(v).strip())
            }
        )
        # Build lookup for relation endpoint canonicalization.
        for candidate in [main_name, node.main_name, *alt_names, *(node.alt_names or [])]:
            key = _normalize_name_key(_strip_cluster_suffix(str(candidate)))
            if key and key not in alias_to_main:
                alias_to_main[key] = main_name
        entities.append(
            EntityRecord(
                entity_id=entity_id,
                main_name=main_name,
                alt_names=alt_names,
                classification=node.classification,
                chapter_ids=chapter_ids,
                source_ids=list(chapter_ids),
                actions_by_chapter=actions_by_chapter,
                record_type="merged",
                metadata={"mentions_count": mentions_count, "origin": "merged_graph",
                          "cluster_id": getattr(node, "cluster_id", None)},
                profile_summary=getattr(node, "profile_summary", ""),
                profile_version=getattr(node, "profile_version", 0),
                profile_source_ids=list(getattr(node, "profile_source_ids", [])),
            )
        )
        entity_index.append(
            EntityChapterIndexRecord(
                entity_id=entity_id,
                main_name=main_name,
                chapters=chapter_ids,
                aliases=alt_names,
                mentions_count=mentions_count,
                metadata={"origin": "merged_graph", "cluster_id": getattr(node, "cluster_id", None)},
                profile_summary=getattr(node, "profile_summary", ""),
                profile_version=getattr(node, "profile_version", 0),
                profile_source_ids=list(getattr(node, "profile_source_ids", [])),
            )
        )

    def _canonicalize_endpoint(name: str) -> str:
        raw = _normalize_whitespace(str(name))
        if not raw:
            return raw
        stripped = _strip_cluster_suffix(raw)
        return alias_to_main.get(_normalize_name_key(stripped), stripped)

    for edge in merged_graph.relationships.relationships.values():
        source = _canonicalize_endpoint(edge.object_1)
        target = _canonicalize_endpoint(edge.object_2)
        for desc in edge.description:
            source_ids = [int(v) for v in (desc.source_id or ()) if isinstance(v, int)]
            chapter_ref = source_ids[0] if source_ids else None
            payload = {
                "source": source,
                "target": target,
                "type": desc.type,
                "description": desc.description,
                "source_ids": source_ids,
            }
            relations.append(
                RelationRecord(
                    relation_id=_stable_id("merged_rel", payload),
                    source_entity=source,
                    target_entity=target,
                    type=desc.type,
                    description=_normalize_whitespace(desc.description),
                    chapter_id=chapter_ref,
                    source_id=chapter_ref,
                    record_type="merged",
                    metadata={"source_ids": source_ids, "origin": "merged_graph"},
                )
            )

    return entities, relations, entity_index


def export_snapshot(
    *,
    output_dir: Path,
    book_path: Path,
    max_files: int = 0,
    results_dir: Optional[Path] = None,
    graph_nodes_dir: Optional[Path] = None,
    graph_relations_dir: Optional[Path] = None,
    merged_graph_path: Optional[Path] = None,
    chunk_size: int = 1400,
    chunk_overlap: int = 250,
    expected_chapters: Optional[Dict[int, str]] = None,
) -> Dict[str, Any]:
    """Export snapshot JSONL files from preprocessing artifacts."""

    output_dir.mkdir(parents=True, exist_ok=True)

    raw_entities: List[EntityRecord] = []
    raw_relations: List[RelationRecord] = []
    chapter_ids: List[int] = []

    if results_dir and results_dir.exists():
        raw_entities, raw_relations, chapter_ids = _extract_raw_from_results(results_dir, max_files=max_files)
        if raw_entities:
            logger.info("Raw snapshot extracted from results: entities=%s relations=%s", len(raw_entities), len(raw_relations))

    has_batches = results_dir and (
        (results_dir / "_batch_payloads").exists() or
        (results_dir / "_extraction_coverage.json").exists()
    )
    if not has_batches and not chapter_ids and not raw_entities and graph_nodes_dir and graph_relations_dir:
        raw_entities, raw_relations, chapter_ids = _extract_raw_from_graph_pickles(
            graph_nodes_dir=graph_nodes_dir,
            graph_relations_dir=graph_relations_dir,
            max_files=max_files,
        )
        logger.info(
            "Raw snapshot extracted from graph pickles: entities=%s relations=%s",
            len(raw_entities),
            len(raw_relations),
        )

    merged_entities, merged_relations, entity_index = _extract_merged_entities_and_relations(merged_graph_path)
    if expected_chapters is not None:
        expected_ids = set(expected_chapters)
        if set(chapter_ids) - expected_ids:
            raise ValueError("Raw snapshot includes chapters outside the requested range")
        if any(set(entity.chapter_ids or []) - expected_ids for entity in merged_entities):
            raise ValueError("Merged snapshot includes chapters outside the requested range")
        if any(set((edge.metadata or {}).get("source_ids", [])) - expected_ids
               or (edge.chapter_id is not None and edge.chapter_id not in expected_ids)
               for edge in merged_relations):
            raise ValueError("Relations outside the requested chapter range")
        chapter_ids = sorted(expected_ids)
    if not chapter_ids:
        inferred_ids: set[int] = set()
        for item in merged_entities:
            for cid in item.chapter_ids or []:
                if isinstance(cid, int):
                    inferred_ids.add(cid)
        for item in merged_relations:
            if isinstance(item.chapter_id, int):
                inferred_ids.add(item.chapter_id)
            meta_source_ids = (item.metadata or {}).get("source_ids", [])
            if isinstance(meta_source_ids, list):
                inferred_ids.update(int(v) for v in meta_source_ids if isinstance(v, int))
        chapter_ids = sorted(inferred_ids)

    if not chapter_ids:
        raise RuntimeError(
            "No chapter ids found for snapshot export. "
            "Provide results_dir/graph_* dirs or merged_graph with source_id evidence."
        )

    chapters = _build_chapters(book_path=book_path, chapter_ids=chapter_ids)
    if expected_chapters is not None and {
        ch.chapter_id: ch.text for ch in chapters
    } != {sid: text.strip() for sid, text in expected_chapters.items()}:
        raise ValueError("Snapshot chapters differ from the requested book")
    chapter_title_by_id = {int(ch.chapter_id): str(ch.title) for ch in chapters}

    chunks: List[ChunkRecord] = []
    verification_chunks_path: Optional[Path] = None
    if results_dir:
        candidate = results_dir / "_verification_chunks" / "chunks_source_split_512tok.jsonl"
        if candidate.exists():
            verification_chunks_path = candidate
            chunks = _build_chunks_from_verification_file(
                verification_chunks_path=candidate,
                chapter_ids=chapter_ids,
                chapter_title_by_id=chapter_title_by_id,
            )
            logger.info(
                "Snapshot chunks sourced from verification chunks: %s rows=%s",
                candidate,
                len(chunks),
            )

    if not chunks:
        chunks = _build_chunks(chapters=chapters, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        logger.info(
            "Snapshot chunks sourced from chapter splitter: chunk_size=%s overlap=%s rows=%s",
            chunk_size,
            chunk_overlap,
            len(chunks),
        )

    entities_rows = [asdict(v) for v in raw_entities] + [asdict(v) for v in merged_entities]
    relations_rows = [asdict(v) for v in raw_relations] + [asdict(v) for v in merged_relations]

    # Profile/pair-summary consumers use the merged-only files. Keep these
    # alongside the canonical mixed snapshots instead of leaving stale files.
    _write_jsonl(output_dir / "entities_merged.jsonl", [asdict(v) for v in merged_entities])
    _write_jsonl(output_dir / "relations_merged.jsonl", [asdict(v) for v in merged_relations])

    counts = {
        "chapters": _write_jsonl(output_dir / SNAPSHOT_FILENAMES["chapters"], [asdict(v) for v in chapters]),
        "chunks": _write_jsonl(output_dir / SNAPSHOT_FILENAMES["chunks"], [asdict(v) for v in chunks]),
        "entities": _write_jsonl(output_dir / SNAPSHOT_FILENAMES["entities"], entities_rows),
        "relations": _write_jsonl(output_dir / SNAPSHOT_FILENAMES["relations"], relations_rows),
        "entity_chapter_index": _write_jsonl(
            output_dir / SNAPSHOT_FILENAMES["entity_chapter_index"],
            [asdict(v) for v in entity_index],
        ),
    }

    return {
        "output_dir": str(output_dir),
        "counts": counts,
        "chapter_ids": sorted(set(chapter_ids)),
        "chunks_source": str(verification_chunks_path) if verification_chunks_path else "chapter_splitter",
        "raw_entities": len(raw_entities),
        "merged_entities": len(merged_entities),
        "raw_relations": len(raw_relations),
        "merged_relations": len(merged_relations),
    }
