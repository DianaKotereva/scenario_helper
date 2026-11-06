"""Keep evidence source identity intact when building judge inputs."""
from __future__ import annotations

from typing import Any, Iterable


def action_entries_payload(entries: Iterable[tuple[str, tuple[int, ...]]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for text, sources in entries:
        ids = list(dict.fromkeys(sources))
        sid = ids[0] if len(ids) == 1 else None
        result.append({"description": text, "source_id": sid,
                       "chapter_id": sid, "source_ids": ids})
    return result


def normalize_action_evidence(actions: Any, fallback_sources: tuple[int, ...] = ()) -> list[dict[str, Any]]:
    """Ambiguous provenance remains explicit; never pick the first batch chapter."""
    if isinstance(actions, str):
        actions = [actions]
    result: list[dict[str, Any]] = []
    for item in actions or []:
        if isinstance(item, dict):
            text = str(item.get("description", "")).strip()
            source = item.get("source_id")
            sources = item.get("source_ids", [])
            chapter = item.get("chapter_id")
        elif isinstance(item, str):
            text, source, sources, chapter = item.strip(), None, fallback_sources, None
        else:
            text = str(getattr(item, "action", "")).strip()
            source = getattr(item, "source_id", None)
            sources, chapter = [], getattr(item, "chapter_id", None)
        if not text:
            continue
        if isinstance(source, (list, tuple)):
            sources, source = source, None
        ids = [sid for sid in sources if isinstance(sid, int)]
        if not isinstance(source, int):
            source = ids[0] if len(set(ids)) == 1 else None
        if isinstance(source, int):
            ids = [source]
        result.append({"description": text, "source_id": source,
                       "chapter_id": chapter if isinstance(chapter, int) else source,
                       "source_ids": ids,
                       "source_status": "known" if source is not None else "ambiguous_or_missing"})
    return result
