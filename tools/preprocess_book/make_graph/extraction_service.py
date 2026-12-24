import asyncio
from copy import deepcopy
from pathlib import Path
import hashlib
from uuid import uuid4
import json
import logging
import re
from typing import Any, Dict, List, Optional, Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel

from tools.preprocess_book.config.preprocess_settings import (
    BATCH_STRICT_MERGE,
    BATCH_SIZE,
    ENABLE_PRE_NER_HELPER,
    EXTRACTION_CHAPTER_BATCH_SIZE,
    EXTRACTION_SMALL_CHUNK_OVERLAP,
    EXTRACTION_SMALL_CHUNK_SIZE,
    EXTRACTION_USE_SMALL_CHUNKS,
    PARALLEL_CONCURRENCY,
    PRE_NER_ENABLED,
    PRE_NER_COVERAGE_RETRY,
    PRE_NER_MAX_ENTITIES_PER_BATCH,
    RESULTS_DIR,
)
from tools.preprocess_book.make_graph.pre_ner_helper import (
    build_required_entities_from_chapter_blocks,
)
from tools.preprocess_book.prompts.extract_names import (
    ExtractedNode,
    ExtractedRelation,
    ExtractionPayload,
)

from tools.preprocess_book.services.extraction_coverage import (
    ExtractionCoverage, check_records, current_coverage,
)
from tools.preprocess_book.services.strict_json import strict_object
from tools.preprocess_book.services.extraction_trace import (
    ExtractionTraceError, ainvoke_recorded, extraction_context, save_record,
)

logger = logging.getLogger(__name__)


class ExtractionService:
    """Service for extracting entities and relations from chapter texts."""

    def __init__(
        self, extractor: Any, extractor_relations: Any = None,
        extractor_missing_nodes: Any = None, results_dir: Optional[Path] = None,
        semaphore: Optional[asyncio.Semaphore] = None,
    ) -> None:
        if extractor_relations is None:
            raise ValueError("extractor_relations is required for two-stage extraction")
        self.results_dir = results_dir if results_dir is not None else RESULTS_DIR
        self._semaphore = semaphore
        self.extractor = extractor
        self.extractor_relations = extractor_relations
        self.extractor_missing_nodes = extractor_missing_nodes

    @staticmethod
    def _first_source_id(source_id: Any) -> Optional[int]:
        if isinstance(source_id, int):
            return source_id
        if isinstance(source_id, tuple) and source_id and isinstance(source_id[0], int):
            return source_id[0]
        if isinstance(source_id, list) and source_id and isinstance(source_id[0], int):
            return source_id[0]
        return None

    def _as_dict(self, result: Any) -> Optional[Dict[str, Any]]:
        return self._as_dict_with(self.extractor, result)

    @staticmethod
    def _as_dict_with(extractor: Any, result: Any) -> Optional[Dict[str, Any]]:
        if isinstance(result, dict):
            return dict(result)

        raw_text = None
        if isinstance(result, str):
            raw_text = result
        elif hasattr(result, "content"):
            content = result.content
            if isinstance(content, str):
                raw_text = content
            elif isinstance(content, list):
                text_parts = []
                for item in content:
                    if isinstance(item, str):
                        text_parts.append(item)
                    elif isinstance(item, dict):
                        t = item.get("text")
                        if isinstance(t, str):
                            text_parts.append(t)
                raw_text = "\n".join(text_parts).strip()

        if raw_text:
            try:
                parsed = extractor.parse_json_content(raw_text)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                # For message-like outputs we expect JSON in content.
                # If parsing fails, force retry path instead of silent empty payload.
                return None

        if isinstance(result, BaseModel):
            if hasattr(result, "model_dump"):
                return result.model_dump(mode="json")
            if hasattr(result, "dict"):
                return result.dict()
        return None

    @staticmethod
    def _coerce_evidence_items(items: Any, fallback_source_id: int) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []

        if isinstance(items, str):
            text = items.strip()
            if text:
                out.append(
                    {
                        "source_id": fallback_source_id,
                        "chapter_id": fallback_source_id,
                        "description": text,
                    }
                )
            return out

        if not isinstance(items, list):
            return out

        for item in items:
            if isinstance(item, str):
                text = item.strip()
                if text:
                    out.append(
                        {
                            "source_id": fallback_source_id,
                            "chapter_id": fallback_source_id,
                            "description": text,
                        }
                    )
                continue

            if not isinstance(item, dict):
                continue

            sid = item.get("source_id", fallback_source_id)
            cid = item.get("chapter_id", sid)
            desc = (item.get("description") or "").strip()

            if not isinstance(sid, int):
                sid = fallback_source_id
            if not isinstance(cid, int):
                cid = sid
            if not desc:
                continue

            out.append(
                {
                    "source_id": sid,
                    "chapter_id": cid,
                    "description": desc,
                }
            )

        return out

    @staticmethod
    def _mention_sources(node: dict[str, Any], inputs: set[int] | None = None) -> list[int]:
        supplied = {
            v for v in [node.get("source_id"), node.get("chapter_id"),
                        *(node.get("mention_source_ids") or [])]
            if type(v) is int
        }
        if inputs is None:
            return sorted(supplied)
        if supplied - inputs:
            raise ValueError("Mention binding outside extraction input")
        return sorted(supplied or (inputs if len(inputs) == 1 else set()))

    def _coerce_payload_schema(self, payload: Dict[str, Any], source_id: Any) -> Dict[str, Any]:
        fallback_source_id = self._first_source_id(source_id) or 0

        nodes_in = payload.get("nodes") if isinstance(payload.get("nodes"), list) else []
        relations_in = payload.get("relations") if isinstance(payload.get("relations"), list) else []

        nodes: List[Dict[str, Any]] = []
        for node in nodes_in:
            if not isinstance(node, dict):
                continue
            raw_classification = node.get("classification")
            raw_classification = self._normalize_classification(raw_classification)
            nodes.append(
                {
                    "extraction_ids": list(node.get("extraction_ids") or []),
                    "mention_source_ids": self._mention_sources(node),
                    "main_name": str(node.get("main_name", "")).strip(),
                    "alt_names": node.get("alt_names") if isinstance(node.get("alt_names"), list) else [],
                    "actions": self._coerce_evidence_items(node.get("actions"), fallback_source_id),
                    "classification": raw_classification,
                }
            )

        relations: List[Dict[str, Any]] = []
        for rel in relations_in:
            if not isinstance(rel, dict):
                continue
            descriptions = rel.get("descriptions")
            if descriptions is None and rel.get("description") is not None:
                descriptions = rel.get("description")
            source_node_type = str(rel.get("source_node_type", "")).strip() or "термин"
            target_node_type = str(rel.get("target_node_type", "")).strip() or "термин"
            rel_type = str(rel.get("type", "")).strip() or "СВЯЗАНО_С"

            relations.append(
                {
                    "extraction_ids": list(rel.get("extraction_ids") or []),
                    "source_node_id": str(rel.get("source_node_id", "")).strip(),
                    "source_node_type": source_node_type,
                    "target_node_id": str(rel.get("target_node_id", "")).strip(),
                    "target_node_type": target_node_type,
                    "type": rel_type,
                    "descriptions": self._coerce_evidence_items(descriptions, fallback_source_id),
                }
            )

        return {
            "nodes": nodes,
            "relations": relations,
            "summarization": str(payload.get("summarization", "") or ""),
        }

    @staticmethod
    def _normalize_classification(value: Any) -> str:
        raw = str(value or "").strip().lower().replace("ё", "е")
        if not raw:
            return "термин"
        mapping = {
            "персонаж": "персонаж",
            "персонажи": "персонаж",
            "person": "персонаж",
            "character": "персонаж",
            "место": "место",
            "location": "место",
            "place": "место",
            "организация": "организация",
            "org": "организация",
            "organization": "организация",
            "термин": "термин",
            "term": "термин",
            "сила природы": "сила природы",
            "force": "сила природы",
            "животное": "термин",
            "зверь": "термин",
        }
        return mapping.get(raw, "термин")

    @staticmethod
    def _norm_name(name: Any) -> str:
        if not isinstance(name, str):
            return ""
        return " ".join(name.strip().lower().replace("ё", "е").split())

    @staticmethod
    def _is_capitalized_name(name: Any) -> bool:
        """
        For fast in-batch merge we trust alias-overlap only for
        aliases that look like proper names (start with uppercase).
        """
        if not isinstance(name, str):
            return False
        s = name.strip()
        if not s:
            return False
        for ch in s:
            if ch.isalpha():
                return ch.isupper()
        return False

    @classmethod
    def _entity_match_key(cls, name: Any) -> str:
        """
        Match key with lightweight case normalization:
        supports checks like "?????????" -> "????????".
        """
        n = cls._norm_name(name)
        if not n:
            return ""
        suffixes = (
            "????",
            "???",
            "???",
            "???",
            "???",
            "???",
            "???",
            "??",
            "??",
            "??",
            "??",
            "??",
            "??",
            "??",
            "??",
            "??",
            "??",
            "??",
            "??",
            "??",
            "?",
            "?",
            "?",
            "?",
            "?",
            "?",
            "?",
            "?",
        )
        for suffix in suffixes:
            if len(n) > len(suffix) + 2 and n.endswith(suffix):
                return n[: -len(suffix)]
        return n

    @classmethod
    def _payload_entity_keys(cls, payload: Dict[str, Any]) -> set[str]:
        keys: set[str] = set()
        nodes = payload.get("nodes") if isinstance(payload.get("nodes"), list) else []
        for node in nodes:
            if not isinstance(node, dict):
                continue
            main = node.get("main_name")
            k_main = cls._entity_match_key(main)
            if k_main:
                keys.add(k_main)
            for alias in node.get("alt_names") if isinstance(node.get("alt_names"), list) else []:
                k_alias = cls._entity_match_key(alias)
                if k_alias:
                    keys.add(k_alias)
        return keys

    @staticmethod
    def _dedupe_actions(actions: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        seen: set[tuple] = set()
        for action in actions:
            if not isinstance(action, dict):
                continue
            sid = action.get("source_id")
            cid = action.get("chapter_id")
            desc = str(action.get("description") or "").strip()
            if not isinstance(sid, int) or not isinstance(cid, int) or not desc:
                continue
            key = (sid, cid, desc)
            if key in seen:
                continue
            seen.add(key)
            out.append(action)
        return out

    @staticmethod
    def _normalize_required_class(value: Any) -> str:
        raw = str(value or "").strip().lower().replace("ё", "е")
        if not raw:
            return "термин"
        if raw in {"персонаж", "person", "character"}:
            return "персонаж"
        if raw in {"место", "place", "location"}:
            return "место"
        if raw in {"организация", "org", "organization"}:
            return "организация"
        if raw in {"термин", "term"}:
            return "термин"
        return "термин"

    def _group_missing_mentions_for_retry(
        self,
        missing_required: Sequence[Dict[str, Any]],
    ) -> Dict[str, List[str]]:
        """
        Group missing mentions by semantic class for targeted retry.
        Priority when one mention appears in multiple classes:
        персонаж > место > организация > термин.
        """
        class_priority = {
            "персонаж": 0,
            "место": 1,
            "организация": 2,
            "термин": 3,
        }

        mention_to_class: Dict[str, str] = {}
        mention_to_rank: Dict[str, int] = {}
        mention_to_original: Dict[str, str] = {}

        for item in missing_required:
            if not isinstance(item, dict):
                continue
            mention = str(item.get("main_name", "")).strip()
            if not mention:
                continue
            cls = self._normalize_required_class(item.get("classification"))
            rank = class_priority.get(cls, 3)
            key = self._norm_name(mention)
            if not key:
                continue
            if key not in mention_to_class or rank < mention_to_rank.get(key, 99):
                mention_to_class[key] = cls
                mention_to_rank[key] = rank
                mention_to_original[key] = mention

        buckets: Dict[str, List[str]] = {
            "персонаж": [],
            "место": [],
            "организация": [],
            "термин": [],
        }
        for key, cls in mention_to_class.items():
            buckets.setdefault(cls, []).append(mention_to_original[key])
        return buckets

    def _merge_retry_payload(
        self, base_payload: Dict[str, Any], patch_payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        return self._append_extraction_payloads(base_payload, patch_payload)

    def _append_missing_nodes_payload(
        self, base_payload: Dict[str, Any], patch_payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        return self._append_extraction_payloads(base_payload, patch_payload)

    def _append_relations_payload(
        self, base_payload: Dict[str, Any], patch_payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        result = deepcopy(base_payload)
        result["relations"] = deepcopy(base_payload.get("relations") or []) + deepcopy(
            patch_payload.get("relations") or []
        )
        return result

    def _append_extraction_payloads(
        self,
        base_payload: Dict[str, Any],
        patch_payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        merged = self._append_chunk_nodes_payload(base_payload, patch_payload)
        merged = self._append_relations_payload(merged, patch_payload)
        if not str(merged.get("summarization", "")).strip():
            merged["summarization"] = str(patch_payload.get("summarization", "") or "")
        return merged

    @staticmethod
    def _action_keys(node: Dict[str, Any]) -> set[tuple]:
        out: set[tuple] = set()
        for act in node.get("actions") if isinstance(node.get("actions"), list) else []:
            if not isinstance(act, dict):
                continue
            sid = act.get("source_id")
            cid = act.get("chapter_id")
            desc = str(act.get("description", "")).strip().lower()
            if isinstance(sid, int) and isinstance(cid, int) and desc:
                out.add((sid, cid, desc))
        return out

    @staticmethod
    def _action_scopes(node: Dict[str, Any]) -> set[tuple[int, int]]:
        out: set[tuple[int, int]] = set()
        for act in node.get("actions") if isinstance(node.get("actions"), list) else []:
            if not isinstance(act, dict):
                continue
            sid = act.get("source_id")
            cid = act.get("chapter_id")
            if isinstance(sid, int) and isinstance(cid, int):
                out.add((sid, cid))
        return out

    @staticmethod
    def _action_token_set(node: Dict[str, Any]) -> set[str]:
        tokens: set[str] = set()
        for act in node.get("actions") if isinstance(node.get("actions"), list) else []:
            if not isinstance(act, dict):
                continue
            desc = str(act.get("description", "")).strip().lower().replace("ё", "е")
            if not desc:
                continue
            for token in re.findall(r"\w+", desc, flags=re.UNICODE):
                token = token.strip()
                if len(token) >= 3:
                    tokens.add(token)
        return tokens

    def _build_name_set(self, node: Dict[str, Any]) -> set[str]:
        names: set[str] = set()
        main = self._norm_name(node.get("main_name"))
        if main:
            names.add(main)
        for alias in (
            node.get("alt_names") if isinstance(node.get("alt_names"), list) else []
        ):
            alias_norm = self._norm_name(alias)
            if alias_norm and self._is_capitalized_name(alias):
                names.add(alias_norm)
        return names

    @staticmethod
    def _class_bucket(value: Any) -> str:
        raw = str(value or "").strip().lower().replace("ё", "е")
        if not raw:
            return "термин"
        if "персона" in raw or raw in {"person", "character"}:
            return "персонаж"
        if "мест" in raw or raw in {"place", "location"}:
            return "место"
        if "орган" in raw or raw in {"org", "organization"}:
            return "организация"
        if "сила" in raw or raw in {"force"}:
            return "сила природы"
        return "термин"

    def _has_hard_class_conflict(self, base_node: Dict[str, Any], patch_node: Dict[str, Any]) -> bool:
        base_cls = self._class_bucket(base_node.get("classification"))
        patch_cls = self._class_bucket(patch_node.get("classification"))
        if base_cls == patch_cls:
            return False
        # TERM is weak and can be merged into stronger class if other evidence matches.
        if base_cls == "термин" or patch_cls == "термин":
            return False
        return True

    @staticmethod
    def _jaccard(a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        inter = len(a.intersection(b))
        union = len(a.union(b))
        return (inter / union) if union else 0.0

    def _should_merge_nodes_fast(
        self, base_node: Dict[str, Any], patch_node: Dict[str, Any],
    ) -> bool:
        """Identity is decided by the graph judge, never by lexical shortcuts."""
        return False

    def _append_chunk_nodes_payload(
        self, base_payload: Dict[str, Any], patch_payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Preserve distinct extraction records and all their original names."""
        result = deepcopy(base_payload)
        result["nodes"] = deepcopy(base_payload.get("nodes") or []) + deepcopy(
            patch_payload.get("nodes") or []
        )
        result.setdefault("relations", [])
        result.setdefault("summarization", "")
        self._save_stage("append", result, reason="identity_deferred_to_judge")
        return result

    def _save_stage(self, stage: str, payload: Any, **details: Any) -> None:
        save_record(self.results_dir / "_lineage", f"{uuid4().hex}.json", {
            "stage": stage, "context": extraction_context.get(),
            "payload": payload, **details,
        })

    @staticmethod
    def _small_chunk_spans(text: str) -> List[tuple[int, int]]:
        size = int(EXTRACTION_SMALL_CHUNK_SIZE)
        overlap = int(EXTRACTION_SMALL_CHUNK_OVERLAP)
        if size <= 0 or overlap < 0 or overlap >= size:
            raise ValueError("Chunk limits require 0 <= overlap < size")
        if not text.strip():
            return []
        splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", ". ", " ", ""],
            chunk_size=size,
            chunk_overlap=overlap,
            strip_whitespace=False,
        )
        spans = []
        end = 0
        for part in splitter.split_text(text):
            start = text.find(part, max(0, end - overlap))
            if start < 0 or start > end or start + len(part) <= end:
                # A periodic passage can admit several placements. If the
                # splitter cannot prove a covering span, use direct offsets.
                return ExtractionService._fixed_spans(text, size, overlap)
            end = start + len(part)
            if part.strip():
                trimmed_end = start + len(part.rstrip())
                if not spans or trimmed_end > spans[-1][1]:
                    spans.append((start + len(part) - len(part.lstrip()), trimmed_end))
        if end != len(text):
            return ExtractionService._fixed_spans(text, size, overlap)
        return spans

    @staticmethod
    def _fixed_spans(text: str, size: int, overlap: int) -> List[tuple[int, int]]:
        spans = []
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            if text[start:end].strip():
                spans.append((start, end))
            if end == len(text):
                break
            start = end - overlap
        return spans

    @staticmethod
    def _split_text_for_small_chunk_extraction(text: str) -> List[str]:
        return [text[a:b] for a, b in ExtractionService._small_chunk_spans(text)]

    def _build_small_chunk_blocks(
        self, chapter_blocks: Sequence[Dict[str, Any]]
    ) -> List[List[Dict[str, Any]]]:
        out: List[List[Dict[str, Any]]] = []
        for block in chapter_blocks:
            sid = block.get("source_id")
            cid = block.get("chapter_id", sid)
            text = block.get("text")
            if not isinstance(sid, int) or not isinstance(cid, int) or not isinstance(text, str):
                continue
            for chunk_idx, (start, end) in enumerate(self._small_chunk_spans(text)):
                chunk_text = text[start:end]
                out.append(
                    [
                        {
                            "source_id": sid,
                            "chapter_id": cid,
                            "text": chunk_text,
                            "chunk_idx": chunk_idx,
                            "chunk_id": f"chapter_{sid}_chunk_{chunk_idx}",
                            "char_start": start,
                            "char_end": end,
                        }
                    ]
                )
        return out

    def _build_required_entities(
        self, chapter_blocks: Sequence[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        if not PRE_NER_ENABLED:
            return []
        if not ENABLE_PRE_NER_HELPER:
            return []
        return build_required_entities_from_chapter_blocks(
            chapter_blocks=chapter_blocks,
            max_entities_per_batch=PRE_NER_MAX_ENTITIES_PER_BATCH,
        )

    def _find_missing_required_entities(
        self,
        payload: Dict[str, Any],
        required_entities: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not required_entities:
            return []
        present = self._payload_entity_keys(payload)
        missing: List[Dict[str, Any]] = []
        for req in required_entities:
            match_key = str(req.get("match_key") or self._entity_match_key(req.get("main_name")))
            if not match_key:
                continue
            if match_key not in present:
                missing.append(req)
        return missing

    @staticmethod
    def _inject_required_entities_as_fallback(
        payload: Dict[str, Any],
        required_entities: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        nodes = payload.get("nodes") if isinstance(payload.get("nodes"), list) else []
        relations = payload.get("relations") if isinstance(payload.get("relations"), list) else []
        present_names = {
            str(node.get("main_name", "")).strip()
            for node in nodes
            if isinstance(node, dict)
        }

        added = 0
        for req in required_entities:
            main_name = str(req.get("main_name", "")).strip()
            if not main_name or main_name in present_names:
                continue
            actions = req.get("actions") if isinstance(req.get("actions"), list) else []
            nodes.append(
                {
                    "main_name": main_name,
                    "alt_names": [],
                    "actions": actions,
                    "classification": str(req.get("classification") or "??????"),
                }
            )
            present_names.add(main_name)
            added += 1

        if added:
            logger.warning(
                "Required-entity fallback injected %s nodes after retries",
                added,
            )

        return {
            "nodes": nodes,
            "relations": relations,
            "summarization": str(payload.get("summarization", "") or ""),
        }

    @staticmethod
    def _classification_from_endpoint_type(node_type: Any) -> str:
        raw = str(node_type or "").strip()
        if not raw:
            return "\u0442\u0435\u0440\u043c\u0438\u043d"

        explicit = {
            "EntityClassification.PERSON": "\u043f\u0435\u0440\u0441\u043e\u043d\u0430\u0436",
            "EntityClassification.PLACE": "\u043c\u0435\u0441\u0442\u043e",
            "EntityClassification.ORG": "\u043e\u0440\u0433\u0430\u043d\u0438\u0437\u0430\u0446\u0438\u044f",
            "EntityClassification.TERM": "\u0442\u0435\u0440\u043c\u0438\u043d",
            "EntityClassification.FORCE": "\u0441\u0438\u043b\u0430 \u043f\u0440\u0438\u0440\u043e\u0434\u044b",
        }
        if raw in explicit:
            return explicit[raw]

        raw_l = raw.lower().replace("\u0451", "\u0435")
        if any(token in raw_l for token in ("\u043f\u0435\u0440\u0441\u043e\u043d\u0430", "person", "character")):
            return "\u043f\u0435\u0440\u0441\u043e\u043d\u0430\u0436"
        if any(token in raw_l for token in ("\u043c\u0435\u0441\u0442", "place", "location")):
            return "\u043c\u0435\u0441\u0442\u043e"
        if any(token in raw_l for token in ("\u043e\u0440\u0433\u0430\u043d", "org")):
            return "\u043e\u0440\u0433\u0430\u043d\u0438\u0437\u0430\u0446\u0438\u044f"
        if any(token in raw_l for token in ("\u0441\u0438\u043b\u0430", "force", "nature")):
            return "\u0441\u0438\u043b\u0430 \u043f\u0440\u0438\u0440\u043e\u0434\u044b"
        return "\u0442\u0435\u0440\u043c\u0438\u043d"

    @staticmethod
    def _extract_parenthetical_aliases(name: str) -> List[str]:
        if not isinstance(name, str):
            return []
        aliases: List[str] = []
        for chunk in re.findall(r"\(([^)]+)\)", name):
            for part in re.split(r"[,/;]| или | and ", chunk):
                val = (part or "").strip()
                if val:
                    aliases.append(val)
        return aliases

    def _merge_identity_alias_nodes(
        self, payload: Dict[str, Any], source_id: Any,
    ) -> Dict[str, Any]:
        """Keep homonyms and alias variants separate until identity verification."""
        self._save_stage("clean_identity", payload, source_id=source_id,
                         reason="identity_deferred_to_judge")
        return deepcopy(payload)

    def _enforce_nodes_relations_closure(
        self, payload: Dict[str, Any], source_id: Any
    ) -> Dict[str, Any]:
        """
        Preserve isolated mentions and materialize missing relation endpoints.
        """
        nodes = payload.get("nodes") if isinstance(payload.get("nodes"), list) else []
        relations = (
            payload.get("relations") if isinstance(payload.get("relations"), list) else []
        )

        node_by_norm: Dict[str, Dict[str, Any]] = {}
        for node in nodes:
            if not isinstance(node, dict):
                continue
            main_name = str(node.get("main_name", "")).strip()
            n = self._norm_name(main_name)
            if n and n not in node_by_norm:
                node_by_norm[n] = node

        endpoint_norms: set[str] = set()
        endpoint_meta: Dict[str, Dict[str, Any]] = {}
        for rel in relations:
            if not isinstance(rel, dict):
                continue
            for side in ("source", "target"):
                id_key = f"{side}_node_id"
                type_key = f"{side}_node_type"
                endpoint = str(rel.get(id_key, "")).strip()
                n = self._norm_name(endpoint)
                if not n:
                    continue
                endpoint_norms.add(n)
                if n not in endpoint_meta:
                    endpoint_meta[n] = {
                        "main_name": endpoint,
                        "classification": self._classification_from_endpoint_type(
                            rel.get(type_key)
                        ),
                        "evidence": [],
                    }
                endpoint_meta[n]["evidence"].extend(rel.get("descriptions") or [])

        missing_endpoint_nodes = [n for n in endpoint_norms if n not in node_by_norm]
        for norm_name in missing_endpoint_nodes:
            meta = endpoint_meta.get(norm_name, {})
            main_name = str(meta.get("main_name") or norm_name).strip() or norm_name
            nodes.append({
                "main_name": main_name,
                "alt_names": [],
                "actions": [],
                "mention_source_ids": sorted({
                    row["source_id"] for row in meta.get("evidence", [])
                    if isinstance(row, dict) and type(row.get("source_id")) is int
                }),
                "classification": meta.get("classification", "термин"),
            })
            node_by_norm[norm_name] = nodes[-1]

        if missing_endpoint_nodes:
            logger.warning(
                "Closure auto-fix for source_id=%s: added_nodes=%s added_relations=%s",
                source_id,
                len(missing_endpoint_nodes),
                0,
            )

        return {
            "nodes": nodes,
            "relations": relations,
            "summarization": str(payload.get("summarization", "") or ""),
        }

    @staticmethod
    def _validate_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
        result = ExtractionPayload.model_validate(payload).model_dump(mode="json")
        for kind in ("nodes", "relations"):
            for original, validated in zip(payload.get(kind, []), result[kind]):
                validated["extraction_ids"] = list(original.get("extraction_ids") or [])
                if kind == "nodes":
                    validated["mention_source_ids"] = list(original.get("mention_source_ids") or [])
        return result

    @staticmethod
    def _validate_node_item(node: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            result = ExtractedNode.model_validate(node).model_dump(mode="json")
            result["extraction_ids"] = list(node.get("extraction_ids") or [])
            result["mention_source_ids"] = list(node.get("mention_source_ids") or [])
            return result
        except Exception:
            return None

    @staticmethod
    def _validate_relation_item(rel: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            result = ExtractedRelation.model_validate(rel).model_dump(mode="json")
            result["extraction_ids"] = list(rel.get("extraction_ids") or [])
            return result
        except Exception:
            return None

    def _salvage_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Best-effort salvage: keep only individually valid nodes/relations instead of
        dropping the whole batch when a few items are malformed.
        """
        salvaged_nodes: List[Dict[str, Any]] = []
        for node in payload.get("nodes", []) if isinstance(payload.get("nodes"), list) else []:
            if not isinstance(node, dict):
                continue
            node_copy = dict(node)
            node_copy["classification"] = self._classification_from_endpoint_type(
                node_copy.get("classification")
            )
            valid_node = self._validate_node_item(node_copy)
            if valid_node is not None:
                salvaged_nodes.append(valid_node)

        salvaged_relations: List[Dict[str, Any]] = []
        for rel in payload.get("relations", []) if isinstance(payload.get("relations"), list) else []:
            if not isinstance(rel, dict):
                continue
            rel_copy = dict(rel)
            rel_copy["source_node_type"] = (
                str(rel_copy.get("source_node_type", "")).strip() or "термин"
            )
            rel_copy["target_node_type"] = (
                str(rel_copy.get("target_node_type", "")).strip() or "термин"
            )
            rel_copy["type"] = str(rel_copy.get("type", "")).strip() or "СВЯЗАНО_С"
            valid_rel = self._validate_relation_item(rel_copy)
            if valid_rel is not None:
                salvaged_relations.append(valid_rel)

        return {
            "nodes": salvaged_nodes,
            "relations": salvaged_relations,
            "summarization": str(payload.get("summarization", "") or ""),
        }

    @staticmethod
    def _empty_payload() -> Dict[str, Any]:
        return {"nodes": [], "relations": [], "summarization": ""}

    def _write_invalid_debug(
        self,
        batch_idx: int,
        source_ids: Sequence[int],
        raw_result: Any,
        error_text: str,
    ) -> None:
        debug_dir = self.results_dir / "_invalid_extraction_debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
        source_tag = "_".join(str(sid) for sid in source_ids) if source_ids else "unknown"
        debug_path = debug_dir / f"batch_{batch_idx:03d}_{source_tag}.json"

        raw_dict = self._as_dict(raw_result)
        debug_payload = {
            "batch_idx": batch_idx,
            "source_ids": list(source_ids),
            "error": error_text,
            "raw_result": raw_dict if raw_dict is not None else str(raw_result),
        }
        debug_path.write_text(
            json.dumps(debug_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    async def _retry_normalize_batch_result(
        self,
        batch_idx: int,
        source_ids: Sequence[int],
        chapter_blocks: Sequence[Dict[str, Any]],
        required_entities: Sequence[Dict[str, Any]],
        initial_result: Any,
    ) -> Dict[str, Any]:
        current_result = initial_result
        try:
            normalized = self._normalize_result(current_result, tuple(source_ids))
        except ExtractionTraceError:
            raise
        except Exception as ex:
            logger.warning(
                "Extraction validation failed (single-pass): batch=%s source_ids=%s error=%s",
                batch_idx,
                source_ids,
                ex,
            )
            self._write_invalid_debug(
                batch_idx=batch_idx,
                source_ids=source_ids,
                raw_result=current_result,
                error_text=str(ex),
            )
            raw_payload = self._as_dict(current_result)
            if isinstance(raw_payload, dict):
                coerced = self._coerce_payload_schema(raw_payload, tuple(source_ids))
                salvaged = self._salvage_payload(coerced)
                logger.warning(
                    "Using salvaged payload after single-pass validation: batch=%s source_ids=%s nodes=%s relations=%s",
                    batch_idx,
                    source_ids,
                    len(salvaged.get("nodes", [])),
                    len(salvaged.get("relations", [])),
                )
                if (len(salvaged["nodes"]) != len(coerced["nodes"])
                        or len(salvaged["relations"]) != len(coerced["relations"])):
                    raise ValueError("Extraction validation dropped records") from ex
                normalized = salvaged
            else:
                raise

        missing_sources = self._find_missing_source_ids_in_payload(
            payload=normalized,
            expected_source_ids=source_ids,
        )
        if missing_sources:
            logger.warning(
                "Extraction source coverage missing (single-pass): batch=%s source_ids=%s missing=%s. Keeping partial payload.",
                batch_idx,
                source_ids,
                missing_sources,
            )

        if not PRE_NER_COVERAGE_RETRY:
            return normalized

        missing_required = self._find_missing_required_entities(
            payload=normalized,
            required_entities=required_entities,
        )
        if not missing_required:
            return normalized

        logger.warning(
            "Required entities missing: batch=%s source_ids=%s missing_count=%s. Running targeted add-missing pass.",
            batch_idx,
            source_ids,
            len(missing_required),
        )
        try:
            patch_payload = await self._invoke_missing_entities_patch(
                source_ids=source_ids,
                chapter_blocks=chapter_blocks,
                current_payload=normalized,
                missing_required=missing_required,
            )
            normalized = self._append_missing_nodes_payload(
                base_payload=normalized,
                patch_payload=patch_payload,
            )
            normalized = self._normalize_result(normalized, tuple(source_ids))
        except ExtractionTraceError:
            raise
        except Exception as patch_ex:
            raise RuntimeError(f"Missing-entity pass failed for {source_ids}") from patch_ex

        missing_after_patch = self._find_missing_required_entities(
            payload=normalized,
            required_entities=required_entities,
        )
        if missing_after_patch:
            logger.warning(
                "Required entities still missing after add-missing pass: batch=%s source_ids=%s missing_count=%s. Injecting fallback nodes.",
                batch_idx,
                source_ids,
                len(missing_after_patch),
            )
            normalized = self._inject_required_entities_as_fallback(
                payload=normalized,
                required_entities=missing_after_patch,
            )
            return self._validate_payload(normalized)

        return normalized

    @staticmethod
    def _find_missing_source_ids_in_payload(
        payload: Dict[str, Any],
        expected_source_ids: Sequence[int],
    ) -> List[int]:
        present: set[int] = set()

        nodes = payload.get("nodes") if isinstance(payload.get("nodes"), list) else []
        for node in nodes:
            if not isinstance(node, dict):
                continue
            present.update(node.get("mention_source_ids") or [])
            actions = node.get("actions") if isinstance(node.get("actions"), list) else []
            for action in actions:
                if not isinstance(action, dict):
                    continue
                sid = action.get("source_id")
                if isinstance(sid, int):
                    present.add(int(sid))

        relations = payload.get("relations") if isinstance(payload.get("relations"), list) else []
        for rel in relations:
            if not isinstance(rel, dict):
                continue
            descriptions = rel.get("descriptions") if isinstance(rel.get("descriptions"), list) else []
            for desc in descriptions:
                if not isinstance(desc, dict):
                    continue
                sid = desc.get("source_id")
                if isinstance(sid, int):
                    present.add(int(sid))

        expected = {int(v) for v in expected_source_ids if isinstance(v, int)}
        return sorted(expected - present)

    async def _invoke_raw_llm(
        self,
        llm_input: Dict[str, Any],
        semaphore: Optional[asyncio.Semaphore] = None,
    ) -> Any:
        """
        Invoke LLM without parser to avoid silent parser drops in batch mode.
        JSON parsing and pydantic validation are handled in ExtractionService.
        """
        return await self._invoke_raw_llm_with(self.extractor, llm_input, semaphore)

    async def _invoke_raw_llm_with(
        self, extractor: Any, llm_input: Dict[str, Any],
        semaphore: Optional[asyncio.Semaphore] = None,
        *, kind: str = "nodes",
    ) -> Any:
        prompt = extractor.prompt_template.invoke(llm_input)
        budget = semaphore or getattr(self, "_semaphore", None)

        def process(raw: Any) -> Dict[str, Any]:
            # The general LLM parser can repair truncated JSON. Verify the raw
            # object first, while extraction_trace can still report parse_error.
            content = getattr(raw, "content", raw)
            if isinstance(content, list):
                content = "".join(
                    item if isinstance(item, str) else item.get("text", "")
                    for item in content if isinstance(item, (dict, str))
                )
            original = strict_object(content) if isinstance(content, str) else None
            processed = extractor._process_output(raw)
            payload = original if original is not None else self._as_dict_with(extractor, processed)
            if payload is None:
                raise ValueError("Extraction response is not a JSON object")
            sources = extraction_context.get().get("source_ids")
            check_records(kind, payload.get(kind), set(sources) if sources else None)
            return payload

        async def call() -> Any:
            token = extraction_context.set(dict(
                extraction_context.get(),
                trace_dir=str(self.results_dir / "_extraction_traces"),
            ))
            try:
                return await ainvoke_recorded(extractor, prompt, process)
            finally:
                extraction_context.reset(token)
        if budget is not None:
            async with budget:
                return await call()
        return await call()

    async def _invoke_extraction_for_batch(
        self, source_ids: Sequence[int], chapter_blocks: Sequence[Dict[str, Any]],
        required_entities: Optional[Sequence[Dict[str, Any]]] = None,
        semaphore: Optional[asyncio.Semaphore] = None,
    ) -> Dict[str, Any]:
        extraction_id = uuid4().hex
        blocks = deepcopy(list(chapter_blocks))
        for block in blocks:
            block.setdefault("chunk_id", hashlib.sha256(
                (str(block.get("source_id")) + ":" + str(block.get("text", ""))).encode("utf-8")
            ).hexdigest())
        coverage = current_coverage.get()
        chunk_ids = [block["chunk_id"] for block in blocks]
        context = {
            "run_id": coverage.run_id if coverage else extraction_id,
            "extraction_id": extraction_id, "source_ids": list(source_ids),
            "chapter_blocks": blocks,
        }
        token = extraction_context.set(context)
        try:
            self._save_stage("input", blocks)
            payload = await self._invoke_extraction_for_batch_impl(
                source_ids, blocks, required_entities, semaphore,
            )
            for kind in ("nodes", "relations"):
                for index, item in enumerate(payload.get(kind) or []):
                    if isinstance(item, dict):
                        item["extraction_ids"] = [f"{extraction_id}:{kind}:{index}"]
                        if kind == "nodes":
                            item["mention_source_ids"] = self._mention_sources(
                                item, {b["source_id"] for b in blocks}
                            )
            self._save_stage("chunk_parsed", payload)
            if coverage:
                coverage.completed_chunk_ids.extend(chunk_ids)
                if not payload.get("nodes") and not payload.get("relations"):
                    coverage.empty_chunk_ids.extend(chunk_ids)
            return payload
        except Exception as exc:
            if coverage:
                coverage.failed_chunk_ids.update(dict.fromkeys(chunk_ids, str(exc)))
            self._save_stage("chunk_error", {"type": type(exc).__name__, "error": str(exc)})
            raise
        finally:
            extraction_context.reset(token)

    async def _invoke_extraction_for_batch_impl(
        self,
        source_ids: Sequence[int],
        chapter_blocks: Sequence[Dict[str, Any]],
        required_entities: Optional[Sequence[Dict[str, Any]]] = None,
        semaphore: Optional[asyncio.Semaphore] = None,
    ) -> Dict[str, Any]:
        source_tuple = tuple(int(sid) for sid in source_ids)
        required_entities = list(required_entities or [])

        if required_entities:
            logger.info(
                "Pre-NER helper for source_ids=%s produced required_entities=%s",
                source_tuple,
                len(required_entities),
            )
        required_mentions = [
            str(item.get("main_name", "")).strip()
            for item in required_entities
            if isinstance(item, dict) and str(item.get("main_name", "")).strip()
        ]

        node_input = self.extractor.make_user_prompt(
            text="",
            source_id=source_tuple,
            chapter_blocks=chapter_blocks,
            required_mentions=required_mentions,
        )
        nodes_raw = await self._invoke_raw_llm_with(
            self.extractor,
            node_input,
            semaphore=semaphore,
        )
        nodes_payload = self._as_dict_with(self.extractor, nodes_raw)
        if nodes_payload is None:
            raise ValueError("nodes extraction returned non-json payload")

        known_nodes = nodes_payload.get("nodes")
        if not isinstance(known_nodes, list) or not all(isinstance(n, dict) for n in known_nodes):
            raise ValueError("Invalid nodes extraction result")

        rel_input = self.extractor_relations.make_user_prompt(
            text="",
            known_nodes=known_nodes,
            source_id=source_tuple,
            chapter_blocks=chapter_blocks,
        )
        relations_raw = await self._invoke_raw_llm_with(
            self.extractor_relations, rel_input, semaphore=semaphore, kind="relations",
        )
        relations_payload = self._as_dict_with(self.extractor_relations, relations_raw) or {}
        relations = relations_payload.get("relations")
        if not isinstance(relations, list) or not all(isinstance(r, dict) for r in relations):
            raise ValueError("Invalid relations extraction result")

        return {
            "nodes": nodes_payload.get("nodes", []),
            "relations": relations,
            "summarization": str(nodes_payload.get("summarization", "") or ""),
        }

    async def _invoke_extraction_for_batch_chunked(
        self,
        source_ids: Sequence[int],
        chapter_blocks: Sequence[Dict[str, Any]],
        semaphore: Optional[asyncio.Semaphore] = None,
        chunk_groups: Optional[List[List[Dict[str, Any]]]] = None,
    ) -> Dict[str, Any]:
        """
        Chunk-level extraction for one chapter-batch:
        1) run names+relations on each small chunk asynchronously,
        2) append-merge all chunk payloads,
        3) return merged payload (clean merge is applied later in normalization).
        """
        if chunk_groups is None:
            chunk_groups = self._build_small_chunk_blocks(chapter_blocks)
        if not chunk_groups:
            return {"nodes": [], "relations": [], "summarization": ""}

        async def _run_chunk(chunk_blocks: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
            return await self._invoke_extraction_for_batch(
                source_ids=[block["source_id"] for block in chunk_blocks],
                chapter_blocks=chunk_blocks,
                required_entities=[],
                semaphore=semaphore,
            )

        chunk_results = await asyncio.gather(
            *[_run_chunk(chunk_blocks) for chunk_blocks in chunk_groups],
            return_exceptions=True,
        )

        merged: Dict[str, Any] = {"nodes": [], "relations": [], "summarization": ""}
        failed_chunks = 0
        for result in chunk_results:
            if isinstance(result, ExtractionTraceError):
                raise result
            if isinstance(result, Exception):
                failed_chunks += 1
                continue
            if not isinstance(result, dict):
                failed_chunks += 1
                continue
            merged = self._append_extraction_payloads(merged, result)

        if failed_chunks:
            self._save_stage("partial_append", merged, source_ids=source_ids)
            raise RuntimeError(f"Incomplete extraction: {failed_chunks}/{len(chunk_groups)} failed")
        logger.info(
            "Small-chunk extraction merged: source_ids=%s chunks=%s nodes=%s relations=%s",
            tuple(source_ids),
            len(chunk_groups),
            len(merged.get("nodes", [])),
            len(merged.get("relations", [])),
        )
        return merged

    async def _invoke_missing_entities_patch(
        self,
        source_ids: Sequence[int],
        chapter_blocks: Sequence[Dict[str, Any]],
        current_payload: Dict[str, Any],
        missing_required: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        source_tuple = tuple(int(sid) for sid in source_ids)
        grouped_mentions = self._group_missing_mentions_for_retry(missing_required)
        total_mentions = sum(len(v) for v in grouped_mentions.values())
        if total_mentions == 0:
            return {"nodes": [], "relations": [], "summarization": ""}

        existing_nodes = (
            current_payload.get("nodes", [])
            if isinstance(current_payload.get("nodes"), list)
            else []
        )
        patch_extractor = self.extractor_missing_nodes or self.extractor

        # Split by class and then by chunk; run all patch chunks asynchronously.
        chunk_size = 50
        class_order = ["персонаж", "место", "организация", "термин"]
        mention_chunks: List[tuple[str, List[str]]] = []
        for cls in class_order:
            mentions = grouped_mentions.get(cls, [])
            for i in range(0, len(mentions), chunk_size):
                mention_chunks.append((cls, mentions[i : i + chunk_size]))

        async def _run_patch_chunk(
            chunk_class: str,
            chunk_mentions: Sequence[str],
        ) -> List[Dict[str, Any]]:
            if self.extractor_missing_nodes is not None:
                node_input = self.extractor_missing_nodes.make_user_prompt(
                    text="",
                    source_id=source_tuple,
                    chapter_blocks=chapter_blocks,
                    missing_mentions=chunk_mentions,
                    existing_nodes=existing_nodes,
                )
            else:
                node_input = self.extractor.make_user_prompt(
                    text="",
                    source_id=source_tuple,
                    chapter_blocks=chapter_blocks,
                    required_mentions=chunk_mentions,
                    existing_nodes=existing_nodes,
                    retry_mode="add_missing_only",
                )

            patch_id = uuid4().hex
            coverage = current_coverage.get()
            token = extraction_context.set({"extraction_id": patch_id,
                "run_id": coverage.run_id if coverage else patch_id,
                "source_ids": list(source_tuple), "chapter_blocks": list(chapter_blocks),
                "stage": "missing_entities", "requested_mentions": list(chunk_mentions)})
            try:
                nodes_raw = await self._invoke_raw_llm_with(patch_extractor, node_input)
            finally:
                extraction_context.reset(token)
            nodes_payload = self._as_dict_with(patch_extractor, nodes_raw)
            if nodes_payload is None or not isinstance(nodes_payload.get("nodes"), list):
                raise ValueError("missing-entities retry returned invalid payload")

            for index, item in enumerate(nodes_payload.get("nodes") or []):
                if isinstance(item, dict):
                    item["extraction_ids"] = [f"{patch_id}:nodes:{index}"]
                    item["mention_source_ids"] = self._mention_sources(
                        item, {b["source_id"] for b in chapter_blocks}
                    )
            self._save_stage("missing_patch_parsed", nodes_payload, extraction_id=patch_id)
            # Hard filter: keep only nodes from this chunk.
            allowed_keys = {
                self._entity_match_key(x)
                for x in chunk_mentions
                if self._entity_match_key(x)
            }
            filtered_nodes: List[Dict[str, Any]] = []
            for node in (
                nodes_payload.get("nodes", [])
                if isinstance(nodes_payload.get("nodes"), list)
                else []
            ):
                if not isinstance(node, dict):
                    continue
                node_keys = {self._entity_match_key(node.get("main_name"))}
                for alias in (
                    node.get("alt_names")
                    if isinstance(node.get("alt_names"), list)
                    else []
                ):
                    node_keys.add(self._entity_match_key(alias))
                node_keys.discard("")
                if node_keys.intersection(allowed_keys):
                    filtered_nodes.append(node)
            return filtered_nodes

        chunk_results = await asyncio.gather(
            *[_run_patch_chunk(cls, chunk) for cls, chunk in mention_chunks],
            return_exceptions=True,
        )

        nodes: List[Dict[str, Any]] = []
        for result in chunk_results:
            if isinstance(result, ExtractionTraceError):
                raise result
            if isinstance(result, Exception):
                raise result
            nodes.extend(result)
        payload = {"nodes": nodes, "relations": [], "summarization": ""}
        self._save_stage("missing_patch", payload)
        return payload

    async def _invoke_raw_batch(
        self,
        groups_meta: List[Dict[str, Any]],
        concurrency: int,
    ) -> List[Any]:
        semaphore = getattr(self, "_semaphore", None) or asyncio.Semaphore(max(1, int(concurrency or 1)))
        self._semaphore = semaphore

        async def _one(group: Dict[str, Any]) -> Any:
            try:
                if EXTRACTION_USE_SMALL_CHUNKS:
                    return await self._invoke_extraction_for_batch_chunked(
                        source_ids=group["source_ids"],
                        chapter_blocks=group["chapter_blocks"],
                        chunk_groups=group["chunk_groups"],
                        semaphore=semaphore,
                    )
                return await self._invoke_extraction_for_batch(
                    source_ids=group["source_ids"],
                    chapter_blocks=group["chapter_blocks"],
                    required_entities=group.get("required_entities") or [],
                    semaphore=semaphore,
                )
            except Exception as ex:  # noqa: BLE001
                return ex

        tasks = [_one(group) for group in groups_meta]
        return await asyncio.gather(*tasks)

    def _normalize_result(self, result: Any, source_id: Any) -> Dict[str, Any]:
        if isinstance(result, ExtractionTraceError):
            raise result
        payload = self._as_dict(result)
        if payload is None:
            raise ValueError(
                f"Extraction payload for source_id={source_id} is invalid ({type(result)})"
            )

        coerced = self._coerce_payload_schema(payload, source_id)
        coerced = self._merge_identity_alias_nodes(coerced, source_id)
        coerced = self._enforce_nodes_relations_closure(coerced, source_id)
        validated = self._validate_payload(coerced)
        self._save_stage("clean_validated", validated, source_id=source_id)
        return validated

    @staticmethod
    def _extract_chapter_blocks(doc: Document) -> Optional[List[Dict[str, Any]]]:
        metadata = doc.metadata or {}

        blocks = metadata.get("chapter_blocks") or metadata.get("batch_chapters")
        if isinstance(blocks, list):
            normalized = []
            for item in blocks:
                if not isinstance(item, dict):
                    continue
                sid = item.get("source_id")
                text = item.get("text")
                if isinstance(sid, int) and isinstance(text, str) and text.strip():
                    normalized.append(
                        {
                            "source_id": sid,
                            "chapter_id": item.get("chapter_id", sid),
                            "text": text,
                        }
                    )
            return normalized or None

        chapter_texts = metadata.get("chapter_texts")
        source_id = metadata.get("source_id")
        if isinstance(chapter_texts, list) and isinstance(source_id, (tuple, list)):
            source_ids = [sid for sid in source_id if isinstance(sid, int)]
            normalized = []
            for sid, text in zip(source_ids, chapter_texts):
                if isinstance(text, str) and text.strip():
                    normalized.append(
                        {"source_id": sid, "chapter_id": sid, "text": text}
                    )
            return normalized or None

        return None

    def _count_name_hits(self, payload: Dict[str, Any], token: str) -> int:
        target = self._norm_name(token)
        if not target:
            return 0
        nodes = payload.get("nodes") if isinstance(payload.get("nodes"), list) else []
        count = 0
        for node in nodes:
            if not isinstance(node, dict):
                continue
            names = [str(node.get("main_name", ""))]
            names.extend(
                str(x) for x in (node.get("alt_names") if isinstance(node.get("alt_names"), list) else [])
            )
            names_blob = " | ".join(names)
            if target in self._norm_name(names_blob):
                count += 1
        return count

    async def extract_from_texts_async(
        self,
        texts: List[Document],
        concurrency: int = 5,
    ) -> List[str]:
        coverage = ExtractionCoverage(self.results_dir)
        token = current_coverage.set(coverage)
        try:
            coverage.save("running")
            result = await self._extract_batches(texts, concurrency, coverage)
            coverage.finish()
            return result
        except Exception as exc:
            if not coverage.errors:
                coverage.errors.append(str(exc))
                coverage.save("partial" if coverage.completed_chunk_ids else "failed")
            raise
        finally:
            current_coverage.reset(token)

    async def _extract_batches(
        self, texts: List[Document], concurrency: int, coverage: ExtractionCoverage,
    ) -> List[str]:
        groups_meta: List[Dict[str, Any]] = []
        all_summarizations: List[str] = ["" for _ in texts]

        valid_entries: List[Dict[str, Any]] = []
        for idx, text in enumerate(texts):
            source_id = text.metadata.get("source_id")
            if type(source_id) is not int:
                raise ValueError(f"Invalid source_id at input {idx}")
            valid_entries.append(
                {
                    "index": idx,
                    "source_id": source_id,
                    "chapter_id": int(text.metadata.get("chapter_id", source_id)),
                    "text": text.page_content,
                }
            )

        if not valid_entries:
            logger.warning("No valid texts for extraction")
            return all_summarizations

        chapter_batch_size = max(1, int(EXTRACTION_CHAPTER_BATCH_SIZE or BATCH_SIZE or 5))

        for start in range(0, len(valid_entries), chapter_batch_size):
            batch_entries = valid_entries[start : start + chapter_batch_size]
            source_tuple = tuple(entry["source_id"] for entry in batch_entries)
            chapter_blocks = [
                {
                    "source_id": entry["source_id"],
                    "chapter_id": entry["chapter_id"],
                    "text": entry["text"],
                }
                for entry in batch_entries
            ]
            tag = f"batch_{len(groups_meta):03d}_{source_tuple[0]}_{source_tuple[-1]}"
            coverage.packages[f"{tag}.json"] = {"source_ids": list(source_tuple)}
            for block in chapter_blocks:
                block["chunk_id"] = f"chapter_{block['source_id']}_full"
            chunk_groups = (
                self._build_small_chunk_blocks(chapter_blocks)
                if EXTRACTION_USE_SMALL_CHUNKS else [chapter_blocks]
            )
            coverage.expected_chunk_ids.extend(
                block["chunk_id"] for group in chunk_groups for block in group
            )
            required_entities = self._build_required_entities(chapter_blocks)
            groups_meta.append(
                {
                    "source_ids": source_tuple,
                    "chunk_groups": chunk_groups,
                    "indices": [entry["index"] for entry in batch_entries],
                    "chapter_blocks": chapter_blocks,
                    "required_entities": required_entities,
                }
            )

        logger.info(
            "Starting extraction for %s chapter-batches (batch_size=%s) with concurrency=%s mode=%s",
            len(groups_meta),
            chapter_batch_size,
            concurrency,
            "small_chunks" if EXTRACTION_USE_SMALL_CHUNKS else "regular",
        )
        coverage.save("running")
        results = await self._invoke_raw_batch(groups_meta, concurrency=concurrency)

        batch_append_dir = self.results_dir / "_batch_append_payloads"
        batch_clean_dir = self.results_dir / "_batch_payloads"
        batch_report_dir = self.results_dir / "_batch_reports"
        batch_append_dir.mkdir(parents=True, exist_ok=True)
        batch_clean_dir.mkdir(parents=True, exist_ok=True)
        batch_report_dir.mkdir(parents=True, exist_ok=True)

        for group_idx, (raw_result, meta) in enumerate(zip(results, groups_meta)):
            source_tuple = meta["source_ids"]
            batch_tag = f"batch_{group_idx:03d}_{source_tuple[0]}_{source_tuple[-1]}"
            try:
                logger.info(
                    "Extraction batch start: idx=%s source_ids=%s",
                    group_idx,
                    source_tuple,
                )
                if isinstance(raw_result, Exception):
                    raise raw_result
                raw_payload = self._as_dict(raw_result)
                append_payload: Dict[str, Any]
                if isinstance(raw_payload, dict):
                    append_payload = self._coerce_payload_schema(raw_payload, tuple(source_tuple))
                else:
                    append_payload = self._empty_payload()

                append_dump_path = batch_append_dir / f"{batch_tag}.append.json"
                append_dump_path.write_text(
                    json.dumps(append_payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

                normalized = await self._retry_normalize_batch_result(
                    batch_idx=group_idx,
                    source_ids=source_tuple,
                    chapter_blocks=meta["chapter_blocks"],
                    required_entities=meta.get("required_entities") or [],
                    initial_result=raw_result,
                )
                summary_text = normalized.get("summarization", "")

                batch_dump_path = batch_clean_dir / f"{batch_tag}.json"
                batch_dump_path.write_text(
                    json.dumps(normalized, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

                coverage.packages[batch_dump_path.name]["sha256"] = hashlib.sha256(
                    batch_dump_path.read_bytes()
                ).hexdigest()
                required_entities = meta.get("required_entities") or []
                missing_before = self._find_missing_required_entities(
                    payload=append_payload,
                    required_entities=required_entities,
                )
                missing_after = self._find_missing_required_entities(
                    payload=normalized,
                    required_entities=required_entities,
                )
                batch_report = {
                    "batch_idx": group_idx,
                    "source_ids": list(source_tuple),
                    "mode": "small_chunks" if EXTRACTION_USE_SMALL_CHUNKS else "regular",
                    "nodes_before_append": len(append_payload.get("nodes", [])),
                    "relations_before_append": len(append_payload.get("relations", [])),
                    "nodes_after_clean": len(normalized.get("nodes", [])),
                    "relations_after_clean": len(normalized.get("relations", [])),
                    "required_entities_count": len(required_entities),
                    "missing_required_before_clean": len(missing_before),
                    "missing_required_after_clean": len(missing_after),
                    "key_hits": {
                        "aenarion": self._count_name_hits(normalized, "аэнарион"),
                        "aenarion_guard": self._count_name_hits(normalized, "аэнарион защит"),
                        "ciandros": self._count_name_hits(normalized, "циандрос"),
                        "silanna": self._count_name_hits(normalized, "силанна"),
                    },
                    "append_payload_path": str(append_dump_path),
                    "clean_payload_path": str(batch_dump_path),
                }
                batch_report_path = batch_report_dir / f"{batch_tag}.report.json"
                batch_report_path.write_text(
                    json.dumps(batch_report, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

                for sid in source_tuple:
                    if sid % 5 == 0:
                        logger.info(
                            "Extraction progress marker: chapter source_id=%s",
                            sid,
                        )

                for text_idx in meta["indices"]:
                    if 0 <= text_idx < len(all_summarizations):
                        all_summarizations[text_idx] = summary_text
                logger.info(
                    "Extraction batch finish: idx=%s source_ids=%s nodes=%s relations=%s",
                    group_idx,
                    source_tuple,
                    len(normalized.get("nodes", [])),
                    len(normalized.get("relations", [])),
                )
            except ExtractionTraceError:
                raise
            except Exception as ex:
                coverage.errors.append(f"{batch_tag}: {type(ex).__name__}: {ex}")
                logger.error(
                    "Error while handling extraction batch idx=%s source_ids=%s: %s",
                    group_idx,
                    source_tuple,
                    ex,
                    exc_info=True,
                )

        logger.info(
            "Extraction completed: %s/%s summaries",
            len([s for s in all_summarizations if s]),
            len(texts),
        )
        return all_summarizations

    def extract_from_texts(
        self,
        texts: List[Document],
        concurrency: Optional[int] = None,
    ) -> List[str]:
        concurrency = concurrency or PARALLEL_CONCURRENCY
        return asyncio.run(self.extract_from_texts_async(texts, concurrency))
