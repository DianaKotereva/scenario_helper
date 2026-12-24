"""
Quality gates for preprocess pipeline.

These checks are fail-fast: any mismatch raises ValueError.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import Dict, Iterable, List, Tuple

from langchain_core.documents import Document

from src.utils.graph_search import BookGraph
from .graph_converter import _node_doc_uid, _relation_doc_uid, _to_int_source_id


REQUIRED_META_COMMON = ("source", "source_id")
REQUIRED_META_BY_SOURCE = {
    "nodes": ("schema_version", "graph_doc_type", "entity_name", "fact_count", "fact_doc_uids", "doc_uid"),
    "relations": (
        "schema_version",
        "graph_doc_type",
        "relation_object_1",
        "relation_object_2",
        "relation_type",
        "fact_count", "fact_doc_uids",
        "doc_uid",
    ),
    "summary": tuple(),
    "book": tuple(),
}


def _stable_fallback_uid(doc: Document) -> str:
    meta = doc.metadata or {}
    source = str(meta.get("source", "unknown"))
    source_id = str(meta.get("source_id", "unknown"))
    payload = f"{source}|{source_id}|{doc.page_content.strip()}"
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()
    return f"{source}:{source_id}:{digest}"


def doc_uid(doc: Document) -> str:
    uid = doc.metadata.get("doc_uid") if doc.metadata else None
    if uid:
        return str(uid)
    return _stable_fallback_uid(doc)


FactKey = tuple[str, int, tuple[str, ...], str]


def _expected_facts(graph: BookGraph) -> dict[FactKey, list[str]]:
    """Build the expected multiset from graph records, before grouping."""
    facts: dict[FactKey, list[str]] = {}
    for name, node in graph.nodes.nodes.items():
        for i, action in enumerate(node.actions or []):
            if str(action.action or "").strip():
                sid = _to_int_source_id(action.source_id)
                key = ("nodes", sid, (name,), _node_doc_uid(name, sid, i))
                facts.setdefault(key, []).append(str(action.action).strip())
    for relation in graph.relationships.relationships.values():
        pair = (relation.object_1, relation.object_2)
        for i, desc in enumerate(relation.description or []):
            if str(desc.description or "").strip():
                sid = _to_int_source_id(desc.source_id)
                key = ("relations", sid, pair, _relation_doc_uid(*pair, sid, i))
                facts.setdefault(key, []).append(str(desc.description).strip())
    return facts


def expected_graph_fact_counts(book_graph: BookGraph) -> Tuple[int, int]:
    counts = Counter(k[0] for k, texts in _expected_facts(book_graph).items() for _ in texts)
    return counts["nodes"], counts["relations"]


def _validate_metadata_shape(documents: Iterable[Document]) -> None:
    for idx, doc in enumerate(documents):
        meta = doc.metadata or {}
        missing_common = [k for k in REQUIRED_META_COMMON if k not in meta]
        if missing_common:
            raise ValueError(f"Doc[{idx}] missing common metadata keys: {missing_common}")

        if not isinstance(meta.get("source"), str):
            raise ValueError(f"Doc[{idx}] metadata.source must be str")
        if type(meta.get("source_id")) is not int:
            raise ValueError(f"Doc[{idx}] metadata.source_id must be int")

        source = meta["source"]
        required = REQUIRED_META_BY_SOURCE.get(source, tuple())
        missing_required = [k for k in required if k not in meta]
        if missing_required:
            raise ValueError(
                f"Doc[{idx}] source='{source}' missing required metadata keys: {missing_required}"
            )

        text = (doc.page_content or "").strip()
        if not text:
            raise ValueError(f"Doc[{idx}] has empty page_content")


def _validate_duplicates(documents: Iterable[Document]) -> None:
    uids = [doc_uid(d) for d in documents]
    duplicates = [uid for uid, cnt in Counter(uids).items() if cnt > 1]
    if duplicates:
        preview = duplicates[:10]
        raise ValueError(
            "Duplicate documents detected by doc_uid. "
            f"count={len(duplicates)}, examples={preview}"
        )


def validate_graph_documents(
    documents: List[Document], book_graph: BookGraph,
) -> Dict[str, int]:
    """Count groups separately from facts and reject substitutions across groups."""
    _validate_metadata_shape(documents)
    _validate_duplicates(documents)
    texts = _expected_facts(book_graph)
    expected = Counter({key: len(values) for key, values in texts.items()})
    actual: Counter[FactKey] = Counter()
    groups: Counter[str] = Counter()
    for doc in documents:
        meta = doc.metadata
        source, sid = meta["source"], meta["source_id"]
        if source == "nodes":
            owner = (meta["entity_name"],)
            kind = "node_fact_group"
        elif source == "relations":
            owner = (meta["relation_object_1"], meta["relation_object_2"])
            kind = "relation_fact_group"
        else:
            raise ValueError(f"Unknown graph source {source}")
        ids, count = meta["fact_doc_uids"], meta["fact_count"]
        if (
            meta["graph_doc_type"] != kind or meta.get("chapter_id") != sid
            or type(count) is not int or count < 1
            or not isinstance(ids, list) or len(ids) != count
            or not all(isinstance(uid, str) and uid for uid in ids)
        ):
            raise ValueError(f"Invalid fact group {doc_uid(doc)}")
        groups[source] += 1
        lines = [" -> ".join(owner)]
        for uid in ids:
            key = (source, sid, owner, uid)
            if actual[key] >= expected[key]:
                raise ValueError(f"Unexpected or repeated graph fact: {key}")
            lines.append("- " + texts[key][actual[key]])
            actual[key] += 1
        if doc.page_content != "\n".join(lines):
            raise ValueError(f"Graph text mismatch: {doc_uid(doc)}")
    if actual != expected:
        raise ValueError(
            f"Graph facts mismatch: missing={(expected - actual).most_common(3)}, "
            f"unexpected={(actual - expected).most_common(3)}"
        )
    counts = Counter(k[0] for k in actual.elements())
    return {
        "total_docs": len(documents),
        "nodes_docs": groups["nodes"],
        "relations_docs": groups["relations"],
        "node_facts": counts["nodes"],
        "relation_facts": counts["relations"],
    }


def validate_chapters(chapters: List[Document]) -> Dict[str, int]:
    if not chapters:
        raise ValueError("No chapters found for indexing")

    _validate_metadata_shape(chapters)

    source_ids = [d.metadata["source_id"] for d in chapters]
    dup_source_ids = [sid for sid, cnt in Counter(source_ids).items() if cnt > 1]
    if dup_source_ids:
        raise ValueError(
            "Duplicate chapter source_id detected. "
            f"count={len(dup_source_ids)}, examples={dup_source_ids[:10]}"
        )

    return {"chapters_count": len(chapters)}


def validate_non_chapter_documents(documents: List[Document]) -> Dict[str, int]:
    if not documents:
        raise ValueError("No non-chapter documents prepared for vectorstore")

    _validate_metadata_shape(documents)
    _validate_duplicates(documents)

    by_source = Counter(d.metadata.get("source") for d in documents)
    return dict(by_source)
