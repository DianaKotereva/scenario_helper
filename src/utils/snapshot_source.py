"""Read one explicitly selected local edition for chapter and graph lookups."""
from __future__ import annotations

import hashlib
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from src.config import settings

logger = logging.getLogger(__name__)
Snapshot = dict[str, list[dict[str, Any]]]
Mode = Literal["full", "text_only", "unavailable"]
_FILES = (
    "chapters", "entities_merged", "entities",
    "relations_merged", "relations", "entity_chapter_index", "chapter_summaries",
)


def resolve_snapshot_dir(snapshot_dir: str | None = None) -> Path:
    """Never select another book based on directory modification time."""
    return Path(snapshot_dir or settings.SNAPSHOT_DIR).expanduser().resolve()


def _rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        for i, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{i} expected an object")
                rows.append(row)
    return rows


def _signature(base: Path) -> tuple[tuple[str, int, int], ...]:
    entries = []
    for name in _FILES:
        try:
            stat = (base / f"{name}.jsonl").stat()
        except FileNotFoundError:
            continue
        entries.append((name, stat.st_mtime_ns, stat.st_size))
    return tuple(entries)


def _local_participant(row: dict[str, Any], known: set[int]) -> dict[str, Any]:
    """Admit a legacy hint only with its own name and verifiable book blocks."""
    name = row.get("main_name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Unnamed local participant")

    blocks: list[int] = []

    def add(block: Any) -> None:
        if type(block) is not int or block not in known:
            raise ValueError("Unknown block for local participant")
        if block not in blocks:
            blocks.append(block)

    def add_source(item: dict[str, Any]) -> None:
        refs = [item[k] for k in ("chapter_id", "source_id") if item.get(k) is not None]
        if refs and any(ref != refs[0] for ref in refs):
            raise ValueError("Conflicting local participant sources")
        for ref in refs:
            add(ref)

    add_source(row)
    for field in ("chapters", "chapter_ids", "source_ids"):
        refs = row.get(field) or []
        if not isinstance(refs, list):
            raise ValueError("Invalid local block list")
        for block in refs:
            add(block)
    actions = row.get("actions_by_chapter") or []
    if not isinstance(actions, list):
        raise ValueError("Invalid local actions")
    for action in actions:
        if not isinstance(action, dict) or not isinstance(action.get("summary", ""), str):
            raise ValueError("Invalid local action")
        add_source(action)
        refs = action.get("evidence_refs") or []
        if not isinstance(refs, list) or not all(isinstance(r, dict) for r in refs):
            raise ValueError("Invalid local evidence references")
        for ref in refs:
            add_source(ref)
    if not blocks:
        raise ValueError("Missing local participant source")
    for field in ("aliases", "alt_names"):
        aliases = row.get(field) or []
        if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
            raise ValueError("Invalid local aliases")
    return {**row, "entity_id": None, "chapter_ids": blocks, "chapters": blocks}


def local_details(row: dict[str, Any]) -> dict[str, Any]:
    """Rows without IDs cannot be hydrated after selection by a cross-table join."""
    if row.get("entity_id"):
        return {}
    fields = ("summary", "profile_summary", "actions_by_chapter", "alt_names", "aliases")
    return {key: row[key] for key in fields if key in row}


@lru_cache(maxsize=2)
def _load(
    base: Path, signature: tuple[tuple[str, int, int], ...]
) -> tuple[Mode, Snapshot]:
    names = {name for name, _, _ in signature}
    data: Snapshot = {
        "chapters": [], "entities_merged": [], "relations_merged": [],
        "entity_chapter_index": [],
    }
    source = base / "chapters.jsonl"
    try:
        chapters = _rows(source)
        if not chapters or any(
            not isinstance(row.get("text"), str) or not row["text"].strip()
            or type(row.get("chapter_id")) is not int for row in chapters
        ) or len({row["chapter_id"] for row in chapters}) != len(chapters):
            raise ValueError("Invalid or empty chapters")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
    except (OSError, ValueError) as exc:
        logger.error("Snapshot unavailable at %s: %s", base, exc)
        return "unavailable", data
    data["chapters"] = chapters
    logger.info("Reading snapshot %s chapters_sha256=%s", base, digest)
    try:
        graph = {}
        known = {row["chapter_id"] for row in chapters}
        for key in ("entities_merged", "relations_merged", "entity_chapter_index"):
            name = key if key in names else key.removesuffix("_merged")
            rows = _rows(base / f"{name}.jsonl")
            if key != name:
                rows = [r for r in rows if r.get("record_type", "merged") == "merged"]
            if key == "relations_merged":
                if any(not r.get("source_entity") or not r.get("target_entity") for r in rows):
                    raise ValueError(f"Invalid record in {name}")
            else:
                for i, row in enumerate(rows):
                    eid = row.get("entity_id")
                    if eid is None or (isinstance(eid, str) and not eid.strip()):
                        rows[i] = _local_participant(row, known)
                    elif not eid or type(eid) not in (str, int):
                        raise ValueError(f"Invalid ID in {name}")
                    elif key == "entities_merged" and not (
                        isinstance(row.get("main_name"), str) and row["main_name"].strip()
                    ):
                        raise ValueError(f"Invalid record in {name}")
                if not any(row.get("entity_id") for row in rows):
                    raise ValueError(f"No identified participants in {name}")
            graph[key] = rows
    except (OSError, ValueError) as exc:
        logger.warning("Text-only snapshot at %s: %s", base, exc)
        return "text_only", data
    data.update(graph)
    if "chapter_summaries" in names:
        try:
            summaries = _rows(base / "chapter_summaries.jsonl")
            seen: set[int] = set()
            for row in summaries:
                cid = row.get("chapter_id")
                if (type(cid) is not int or cid not in known or cid in seen
                        or not isinstance(row.get("summary"), str)
                        or not row["summary"].strip()):
                    raise ValueError("Invalid or duplicate chapter summary")
                seen.add(cid)
            if seen != known:
                raise ValueError("Incomplete chapter summaries")
            data["chapter_summaries"] = summaries
        except (OSError, ValueError) as exc:
            logger.warning("Cannot use Scene20 summaries at %s: %s", base, exc)
    return "full", data


def snapshot(snapshot_dir: str = "") -> tuple[Mode, Snapshot]:
    base = resolve_snapshot_dir(snapshot_dir)
    return _load(base, _signature(base))


def snapshot_mode(snapshot_dir: str = "") -> Mode:
    return snapshot(snapshot_dir)[0]
