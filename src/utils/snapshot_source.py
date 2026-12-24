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
    "relations_merged", "relations", "entity_chapter_index",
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
        for key in ("entities_merged", "relations_merged", "entity_chapter_index"):
            name = key if key in names else key.removesuffix("_merged")
            rows = _rows(base / f"{name}.jsonl")
            if key != name:
                rows = [r for r in rows if r.get("record_type", "merged") == "merged"]
            fields = {
                "entities_merged": ("entity_id", "main_name"),
                "relations_merged": ("source_entity", "target_entity"),
                "entity_chapter_index": ("entity_id",),
            }
            if any(not all(row.get(field) for field in fields[key]) for row in rows):
                raise ValueError(f"Invalid record in {name}")
            graph[key] = rows
        if not graph["entities_merged"] or not graph["entity_chapter_index"]:
            raise ValueError("Empty entity data or chapter index")
    except (OSError, ValueError) as exc:
        logger.warning("Text-only snapshot at %s: %s", base, exc)
        return "text_only", data
    data.update(graph)
    return "full", data


def snapshot(snapshot_dir: str = "") -> tuple[Mode, Snapshot]:
    base = resolve_snapshot_dir(snapshot_dir)
    return _load(base, _signature(base))


def snapshot_mode(snapshot_dir: str = "") -> Mode:
    return snapshot(snapshot_dir)[0]
