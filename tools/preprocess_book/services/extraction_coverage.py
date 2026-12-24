"""Run-local extraction accounting, independent of graph/profile settings."""
from __future__ import annotations

from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from tools.preprocess_book.services.extraction_trace import save_record

MARKER = "_extraction_coverage.json"


@dataclass
class ExtractionCoverage:
    directory: Path
    run_id: str = field(default_factory=lambda: uuid4().hex)
    expected_chunk_ids: list[str] = field(default_factory=list)
    completed_chunk_ids: list[str] = field(default_factory=list)
    empty_chunk_ids: list[str] = field(default_factory=list)
    failed_chunk_ids: dict[str, str] = field(default_factory=dict)
    packages: dict[str, dict[str, Any]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def save(self, status: str) -> None:
        record = {k: v for k, v in vars(self).items() if k != "directory"}
        record["status"] = status
        record["missing_chunk_ids"] = sorted(
            set(self.expected_chunk_ids) - set(self.completed_chunk_ids) - set(self.failed_chunk_ids)
        )
        save_record(self.directory, MARKER, record)
        save_record(self.directory / "_coverage_history", f"{self.run_id}.json", record)

    def finish(self) -> None:
        if (self.errors or self.failed_chunk_ids
                or len(set(self.expected_chunk_ids)) != len(self.expected_chunk_ids)
                or Counter(self.completed_chunk_ids) != Counter(self.expected_chunk_ids)
                or any("sha256" not in p for p in self.packages.values())):
            self.save("partial" if self.completed_chunk_ids else "failed")
            raise RuntimeError(f"Incomplete extraction. See {self.directory / MARKER}")
        self.save("complete")


current_coverage: ContextVar[ExtractionCoverage | None] = ContextVar(
    "current_coverage", default=None
)


def verified_packages(directory: Path) -> dict[str, dict[str, Any]] | None:
    marker = directory / MARKER
    if not marker.exists():
        return None
    data = json.loads(marker.read_text(encoding="utf-8"))
    if (data.get("status") != "complete"
            or data.get("failed_chunk_ids") or data.get("errors")
            or len(set(data["expected_chunk_ids"])) != len(data["expected_chunk_ids"])
            or Counter(data["completed_chunk_ids"]) != Counter(data["expected_chunk_ids"])):
        raise ValueError(f"Incomplete extraction: {marker}")
    packages = data["packages"]
    for name, metadata in packages.items():
        path = directory / "_batch_payloads" / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing extraction batch: {path}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["sha256"]:
            raise ValueError(f"Corrupt extraction batch: {path}")
    return packages


def check_records(kind: str, items: Any, source_ids: set[int] | None = None) -> None:
    """Reject malformed records before coercion can turn a failure into []."""
    if not isinstance(items, list):
        raise ValueError(f"Missing or invalid extraction field: {kind}")
    if kind == "nodes":
        required = ("main_name", "classification")
        evidence_field = "actions"
    else:
        required = ("source_node_id", "target_node_id", "type")
        evidence_field = "descriptions"
    for item in items:
        if not isinstance(item, dict) or any(
            not isinstance(item.get(k), str) or not item[k].strip() for k in required
        ):
            raise ValueError(f"Invalid record in {kind}")
        mentions = item.get("mention_source_ids", [])
        if not isinstance(mentions, list) or any(type(v) is not int for v in mentions):
            raise ValueError("Invalid mention provenance")
        bindings = [item[k] for k in ("chapter_id", "source_id") if k in item]
        if (any(type(v) is not int for v in bindings) or len(set(bindings)) > 1
                or (source_ids is not None and (set(bindings) | set(mentions)) - source_ids)):
            raise ValueError(f"Invalid record provenance in {kind}")
        evidence = item.get(evidence_field, [])
        if not isinstance(evidence, list) or (kind == "relations" and not evidence):
            raise ValueError(f"Invalid {evidence_field}")
        for fact in evidence:
            if (not isinstance(fact, dict) or type(fact.get("source_id")) is not int
                    or not isinstance(fact.get("description"), str) or not fact["description"].strip()):
                raise ValueError(f"Invalid evidence in {kind}")
            if (type(fact.get("chapter_id", fact["source_id"])) is not int
                    or fact.get("chapter_id", fact["source_id"]) != fact["source_id"]):
                raise ValueError(f"Conflicting source and chapter in {kind}")
            if source_ids is not None and fact["source_id"] not in source_ids:
                raise ValueError(f"Evidence points outside the extraction source: {kind}")
