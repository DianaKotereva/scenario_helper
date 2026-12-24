from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import logging
import os
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Tuple

if TYPE_CHECKING:
    from tools.preprocess_book.services.entity_profiles import EntityProfileService

from src.utils.graph_search import Action, AllBookNodes, BookGraph, BookNode
from tools.preprocess_book.make_graph.v2_candidate_selector import (
    CandidateSelector,
    normalize_text,
)
from tools.preprocess_book.make_graph.v2_cluster_manager import ClusterManager
from tools.preprocess_book.make_graph.v2_edge_rewriter import EdgeRewriter
from tools.preprocess_book.make_graph.v2_io import append_jsonl, load_results
from tools.preprocess_book.make_graph.v2_llm_judge import LLMJudge
from tools.preprocess_book.make_graph.v2_models import (
    NodeEvent,
    RepairCandidate,
    VerificationDecision,
)
from tools.preprocess_book.config.preprocess_settings import V2_VERIFICATION_LAST_N
from tools.preprocess_book.storage.storage import FileManager

from tools.preprocess_book.services.action_evidence import action_entries_payload

logger = logging.getLogger(__name__)

GENERIC_NAME_TOKENS = {
    "тень",
    "чародей",
    "колдун",
    "маг",
    "король",
    "королева",
    "бог",
    "боги",
    "эльф",
    "эльфы",
    "люди",
    "страж",
    "стражи",
}
GENERIC_NAME_PREFIXES = (
    "мать ",
    "отец ",
    "сын ",
    "дочь ",
    "дом ",
)
KINSHIP_PATTERNS = {
    "child_of": [
        re.compile(r"\bсын\s+([а-яa-zё][а-яa-zё-]{2,})", re.IGNORECASE),
        re.compile(r"\bдочь\s+([а-яa-zё][а-яa-zё-]{2,})", re.IGNORECASE),
    ],
    "parent_of": [
        re.compile(r"\bотец\s+([а-яa-zё][а-яa-zё-]{2,})", re.IGNORECASE),
        re.compile(r"\bмать\s+([а-яa-zё][а-яa-zё-]{2,})", re.IGNORECASE),
    ],
    "grandchild_of": [
        re.compile(r"\bвнук\s+([а-яa-zё][а-яa-zё-]{2,})", re.IGNORECASE),
        re.compile(r"\bвнучка\s+([а-яa-zё][а-яa-zё-]{2,})", re.IGNORECASE),
    ],
}
KINSHIP_ALIAS_PREFIXES = (
    "сын ",
    "дочь ",
    "отец ",
    "мать ",
    "внук ",
    "внучка ",
)
ROLE_LIKE_TOKENS = {
    "отец",
    "мать",
    "сын",
    "дочь",
    "внук",
    "внучка",
    "мальчик",
    "девочка",
    "ребёнок",
    "ребенок",
    "жена",
    "муж",
    "невеста",
    "жених",
    "король",
    "королева",
    "принц",
    "принцесса",
    "мачеха",
    "будущий",
    "будущая",
    "будущее",
}
ROLE_LIKE_PREFIXES = (
    "сын ",
    "дочь ",
    "отец ",
    "мать ",
    "внук ",
    "внучка ",
    "будущий ",
    "будущая ",
    "будущее ",
    "моя ",
    "мой ",
    "мальчик",
    "девочка",
)


class VerificationPipelineV2:
    def __init__(
        self,
        results_dir: Path,
        output_path: Path,
        logs_path: Path,
        top_k: int = 5,
        llm_type: str | None = None,
        llm_enabled: bool = True,
        max_files: int | None = None,
        enable_bridge_merge: bool = True,
        judge_concurrency: int | None = None,
        strict_source_coverage: bool | None = None,
        strict_extraction_coverage: bool | None = None,
        repair_exact_name_only: bool = True,
        verification_last_n: int = V2_VERIFICATION_LAST_N,
        verification_snippets_top_k: int = 5,
        summary_interval: int = 0,
        profile_service: EntityProfileService | None = None,
        semaphore: asyncio.Semaphore | None = None,
        expected_source_ids: set[int] | None = None,
    ):
        self.results_dir = results_dir
        self.output_path = output_path
        self.logs_path = logs_path
        self.top_k = top_k
        self.max_files = max_files
        self.expected_source_ids = expected_source_ids
        self.enable_bridge_merge = enable_bridge_merge
        from tools.preprocess_book.config.preprocess_settings import PARALLEL_CONCURRENCY
        self.judge_concurrency = max(1, judge_concurrency or PARALLEL_CONCURRENCY)
        self.strict_source_coverage = (
            bool(strict_source_coverage)
            if strict_source_coverage is not None
            else os.getenv("V2_STRICT_SOURCE_COVERAGE", "false").lower()
            in {"1", "true", "yes", "on"}
        )
        self.strict_extraction_coverage = (
            bool(strict_extraction_coverage)
            if strict_extraction_coverage is not None
            else os.getenv("V2_STRICT_EXTRACTION_COVERAGE", "false").lower()
            in {"1", "true", "yes", "on"}
        )
        self.repair_exact_name_only = bool(repair_exact_name_only)
        self.verification_last_n = int(verification_last_n)
        self.verification_snippets_top_k = max(1, int(verification_snippets_top_k))

        self.selector = CandidateSelector(top_k=top_k)
        self.alias_append_log_path = self.logs_path.with_name(
            f"{self.logs_path.stem}.alias_append_log.jsonl"
        )
        self.cluster_manager = ClusterManager(
            alias_append_logger=lambda row: append_jsonl(self.alias_append_log_path, row)
        )
        self.judge = LLMJudge(
            llm_type=llm_type,
            enabled=llm_enabled,
            verification_last_n=self.verification_last_n,
            verification_snippets_top_k=self.verification_snippets_top_k,
        )
        self._judge_semaphore = semaphore or asyncio.Semaphore(self.judge_concurrency)
        self.summary_interval = int(summary_interval)
        if self.summary_interval < 0:
            raise ValueError("summary_interval must be nonnegative")
        self._completed_profile_sources: set[int] = set()
        self.profile_service = profile_service
        if self.summary_interval and self.profile_service is None:
            from tools.preprocess_book.services.entity_profiles import EntityProfileService
            from tools.preprocess_book.utils.llm_factory import create_llm
            self.profile_service = EntityProfileService(
                create_llm(llm_type=llm_type), self._judge_semaphore,
                self.logs_path.with_name(f"{self.logs_path.stem}.profiles.jsonl"),
            )
        self.dropped_relations_log_path = self.logs_path.with_name(
            f"{self.logs_path.stem}.dropped_relations.jsonl"
        )

    @staticmethod
    def _extract_source_ids_from_payload(payload: dict) -> set[int]:
        source_ids: set[int] = set()
        nodes = payload.get("nodes") if isinstance(payload.get("nodes"), list) else []
        relations = (
            payload.get("relations")
            if isinstance(payload.get("relations"), list)
            else []
        )

        for node in nodes:
            if not isinstance(node, dict):
                continue
            source_ids.update(node.get("mention_source_ids") or [])
            for action in (
                node.get("actions") if isinstance(node.get("actions"), list) else []
            ):
                if isinstance(action, dict) and isinstance(
                    action.get("source_id"), int
                ):
                    source_ids.add(int(action["source_id"]))

        for rel in relations:
            if not isinstance(rel, dict):
                continue
            for desc in (
                rel.get("descriptions")
                if isinstance(rel.get("descriptions"), list)
                else []
            ):
                if isinstance(desc, dict) and isinstance(desc.get("source_id"), int):
                    source_ids.add(int(desc["source_id"]))

        return source_ids

    def _extract_source_ids_from_clusters(self) -> set[int]:
        source_ids: set[int] = set()
        for cluster in self.cluster_manager.get_active_clusters().values():
            source_ids.update(cluster.mention_source_ids)
            for _action, sid in cluster.actions:
                if isinstance(sid, tuple):
                    source_ids.update(int(v) for v in sid if isinstance(v, int))
                elif isinstance(sid, int):
                    source_ids.add(int(sid))
        return source_ids

    @staticmethod
    def _extract_source_ids_from_relations_by_source(
        relations_by_source: Dict[Tuple[int, ...], List[dict]],
    ) -> set[int]:
        source_ids: set[int] = set()
        for rel_list in relations_by_source.values():
            for rel in rel_list:
                if not isinstance(rel, dict):
                    continue
                for desc in (
                    rel.get("descriptions")
                    if isinstance(rel.get("descriptions"), list)
                    else []
                ):
                    if isinstance(desc, dict) and isinstance(
                        desc.get("source_id"), int
                    ):
                        source_ids.add(int(desc["source_id"]))
        return source_ids

    @staticmethod
    def _confidence_bonus(confidence: str) -> float:
        value = normalize_text(confidence)
        if value in {"высокий", "high"}:
            return 0.10
        if value in {"средний", "medium"}:
            return 0.04
        if value in {"низкий", "low"}:
            return -0.03
        return 0.0

    @staticmethod
    def _main_to_canonical_score(main_name: str, canonical_name: str) -> float:
        return SequenceMatcher(
            None,
            normalize_text(main_name),
            normalize_text(canonical_name),
        ).ratio()

    @staticmethod
    def _cluster_support(cluster) -> float:
        return ClusterManager.cluster_support_score(cluster)

    @staticmethod
    def _event_main_hits_cluster_alias(event: NodeEvent, cluster) -> bool:
        main_norm = normalize_text(event.main_name)
        if not main_norm:
            return False
        if not VerificationPipelineV2._is_anchor_name(event.main_name):
            return False
        names = VerificationPipelineV2._cluster_anchor_alias_set(cluster)
        return main_norm in names

    @staticmethod
    def _passes_repair_acceptance_rules(cand: RepairCandidate) -> bool:
        if cand.name_score >= 0.90:
            return True
        if cand.mention_score >= 1.0:
            return True
        if cand.alias_score >= 0.45 and cand.name_score >= 0.70:
            return True
        return False

    @staticmethod
    def _extract_kinship_signature(text: str) -> Dict[str, set[str]]:
        norm = normalize_text(text)
        signature = {k: set() for k in KINSHIP_PATTERNS}
        if not norm:
            return signature
        for kind, patterns in KINSHIP_PATTERNS.items():
            for pattern in patterns:
                for match in pattern.finditer(norm):
                    anchor = normalize_text(match.group(1))
                    if anchor:
                        signature[kind].add(anchor)
        return signature

    @staticmethod
    def _cluster_kinship_signature(cluster) -> Dict[str, set[str]]:
        payload = " ".join(
            [cluster.canonical_name]
            + list(cluster.alt_names)
            + list(getattr(cluster, "kinship_aliases", []))
            + [cluster.profile_text(last_n=24)]
        )
        return VerificationPipelineV2._extract_kinship_signature(payload)

    @staticmethod
    def _anchors_overlap(a: set[str], b: set[str], min_ratio: float = 0.84) -> bool:
        if not a or not b:
            return False
        for left in a:
            for right in b:
                if left == right:
                    return True
                if SequenceMatcher(None, left, right).ratio() >= min_ratio:
                    return True
        return False

    @staticmethod
    def _hard_negative_reason(cluster_a, cluster_b) -> str | None:
        sig_a = VerificationPipelineV2._cluster_kinship_signature(cluster_a)
        sig_b = VerificationPipelineV2._cluster_kinship_signature(cluster_b)
        name_a = normalize_text(cluster_a.canonical_name)
        name_b = normalize_text(cluster_b.canonical_name)
        same_main_name = bool(name_a and name_b and name_a == name_b)

        # Different parent anchors for same kinship role.
        if (
            sig_a["child_of"]
            and sig_b["child_of"]
            and not VerificationPipelineV2._anchors_overlap(
                sig_a["child_of"], sig_b["child_of"]
            )
        ):
            # For identical canonical names, prefer name identity over noisy kinship anchors.
            if same_main_name:
                return None
            return "hard_negative:child_of_conflict"

        if (
            sig_a["grandchild_of"]
            and sig_b["grandchild_of"]
            and not VerificationPipelineV2._anchors_overlap(
                sig_a["grandchild_of"], sig_b["grandchild_of"]
            )
        ):
            return "hard_negative:grandchild_of_conflict"

        # Impossible cycle: one cluster says child_of(X), another says parent_of(X).
        if VerificationPipelineV2._anchors_overlap(
            sig_a["child_of"], sig_b["parent_of"]
        ):
            return "hard_negative:child_parent_cycle"
        if VerificationPipelineV2._anchors_overlap(
            sig_b["child_of"], sig_a["parent_of"]
        ):
            return "hard_negative:child_parent_cycle"
        # Direct parent-child contradiction by canonical names.
        if name_a and name_a in sig_b["child_of"]:
            return "hard_negative:canonical_child_parent_cycle"
        if name_b and name_b in sig_a["child_of"]:
            return "hard_negative:canonical_child_parent_cycle"

        return None

    @staticmethod
    def _is_role_like_label(value: str) -> bool:
        norm = normalize_text(value)
        if not norm:
            return False
        if any(norm.startswith(prefix) for prefix in ROLE_LIKE_PREFIXES):
            return True
        tokens = [t for t in norm.split(" ") if t]
        if len(tokens) == 1 and tokens[0] in ROLE_LIKE_TOKENS:
            return True
        return False

    @staticmethod
    def _strong_alias_set(cluster) -> set[str]:
        values: set[str] = {cluster.canonical_name}
        values.update(getattr(cluster, "alt_names", []))
        values.update(getattr(cluster, "kinship_aliases", []))
        filtered: set[str] = set()
        for value in values:
            if not VerificationPipelineV2._is_anchor_name(value):
                continue
            normalized = normalize_text(value)
            if not normalized:
                continue
            filtered.add(normalized)
        return filtered

    @staticmethod
    def _has_capitalized_leading_alpha(value: str) -> bool:
        raw = (value or "").strip()
        if not raw:
            return False
        for ch in raw:
            if not ch.isalpha():
                continue
            return ch == ch.upper() and ch != ch.lower()
        return False

    @staticmethod
    def _is_anchor_name(value: str) -> bool:
        if not VerificationPipelineV2._has_capitalized_leading_alpha(value):
            return False
        return not VerificationPipelineV2._is_role_like_label(value)

    @staticmethod
    def _anchor_alias_set(values: List[str]) -> set[str]:
        anchors: set[str] = set()
        for value in values:
            if not VerificationPipelineV2._is_anchor_name(value):
                continue
            normalized = normalize_text(value)
            if normalized:
                anchors.add(normalized)
        return anchors

    @staticmethod
    def _cluster_anchor_alias_set(cluster) -> set[str]:
        values = [cluster.canonical_name]
        values.extend(list(getattr(cluster, "alt_names", [])))
        values.extend(list(getattr(cluster, "kinship_aliases", [])))
        return VerificationPipelineV2._anchor_alias_set(values)

    @staticmethod
    def _passes_non_identical_name_guard(cluster_a, cluster_b, cand: RepairCandidate) -> bool:
        name_a = normalize_text(cluster_a.canonical_name)
        name_b = normalize_text(cluster_b.canonical_name)
        if not name_a or not name_b or name_a == name_b:
            return True

        # Do not merge explicit role labels into canonical entities.
        if VerificationPipelineV2._is_role_like_label(cluster_a.canonical_name):
            return False
        if VerificationPipelineV2._is_role_like_label(cluster_b.canonical_name):
            return False

        aliases_a = VerificationPipelineV2._strong_alias_set(cluster_a)
        aliases_b = VerificationPipelineV2._strong_alias_set(cluster_b)
        explicit_bridge = (name_a in aliases_b) or (name_b in aliases_a)
        lexical_similarity = SequenceMatcher(None, name_a, name_b).ratio()

        # Accept non-identical names only with strong evidence.
        if explicit_bridge:
            return True
        if lexical_similarity >= 0.92:
            return True
        if cand.alias_score >= 0.60 and cand.mention_score >= 1.0:
            return True
        return False

    @staticmethod
    def _is_generic_main_name(main_name: str) -> bool:
        norm = normalize_text(main_name)
        if not norm:
            return False
        for prefix in GENERIC_NAME_PREFIXES:
            if norm.startswith(prefix):
                return True
        tokens = [t for t in norm.split(" ") if t]
        return len(tokens) == 1 and tokens[0] in GENERIC_NAME_TOKENS

    @staticmethod
    def _split_alt_names(alt_names: List[str]) -> tuple[List[str], List[str]]:
        clean: List[str] = []
        kinship: List[str] = []
        for raw in alt_names:
            value = (raw or "").strip()
            if not value:
                continue
            normalized = normalize_text(value)
            if any(normalized.startswith(prefix) for prefix in KINSHIP_ALIAS_PREFIXES):
                if value not in kinship:
                    kinship.append(value)
                continue
            if value not in clean:
                clean.append(value)
        return clean, kinship

    @staticmethod
    def _judge_has_hard_conflict(judge_payload: dict) -> bool:
        flags = judge_payload.get("hard_conflict_flags", [])
        return isinstance(flags, list) and len(flags) > 0

    @staticmethod
    def _normalize_classification(value: str) -> str:
        raw = str(value or "").strip()
        mapping = {
            "EntityClassification.PERSON": "персонаж",
            "EntityClassification.PLACE": "место",
            "EntityClassification.ORG": "организация",
            "EntityClassification.TERM": "термин",
            "EntityClassification.FORCE": "сила природы",
        }
        return mapping.get(raw, raw)

    @staticmethod
    def _flatten_actions(raw_actions) -> str:
        if isinstance(raw_actions, str):
            return raw_actions.strip()
        if not isinstance(raw_actions, list):
            return ""
        chunks: List[str] = []
        for item in raw_actions:
            if isinstance(item, str):
                text = item.strip()
                if text:
                    chunks.append(text)
                continue
            if not isinstance(item, dict):
                continue
            desc = str(item.get("description", "")).strip()
            if not desc:
                continue
            sid = item.get("source_id")
            cid = item.get("chapter_id")
            chunks.append(f"[source_id={sid} chapter_id={cid}] {desc}")
        return ". ".join(chunks)

    @staticmethod
    def _extract_action_entries(
        raw_actions, fallback_source: Tuple[int, ...]
    ) -> List[Tuple[str, Tuple[int, ...]]]:
        entries: List[Tuple[str, Tuple[int, ...]]] = []
        if isinstance(raw_actions, list):
            for item in raw_actions:
                if isinstance(item, dict):
                    desc = str(item.get("description", "")).strip()
                    if not desc:
                        continue
                    sid = item.get("source_id")
                    if isinstance(sid, int):
                        entries.append((desc, (int(sid),)))
                    elif fallback_source:
                        entries.append((desc, fallback_source))
                    continue
                if isinstance(item, str):
                    desc = item.strip()
                    if desc:
                        entries.append((desc, fallback_source))
            return entries
        if isinstance(raw_actions, str):
            desc = raw_actions.strip()
            if desc:
                entries.append((desc, fallback_source))
        return entries

    @staticmethod
    def _event_chapter_id(raw: dict, fallback_source: Tuple[int, ...]) -> int | None:
        actions = raw.get("actions")
        if isinstance(actions, list):
            for item in actions:
                if isinstance(item, dict) and isinstance(item.get("chapter_id"), int):
                    return int(item["chapter_id"])
                if isinstance(item, dict) and type(item.get("source_id")) is int:
                    return item["source_id"]
        known = raw.get("mention_source_ids") or []
        return min(known, default=None)

    def _passes_generic_guard(self, event: NodeEvent, cluster, cand) -> bool:
        if not self._is_generic_main_name(event.main_name):
            return True

        event_main = normalize_text(event.main_name)
        explicit_alias = event_main in self._cluster_anchor_alias_set(cluster)
        # Generic names are allowed only with explicit alias and strong lexical match.
        return explicit_alias and cand.name_score >= 0.90

    def _passes_non_identical_event_anchor_guard(self, event: NodeEvent, cluster) -> bool:
        event_main = normalize_text(event.main_name)
        cluster_canonical = normalize_text(cluster.canonical_name)
        if not event_main or not cluster_canonical:
            return False
        if event_main == cluster_canonical:
            return True

        event_anchors = self._anchor_alias_set([event.main_name] + list(event.alt_names))
        cluster_anchors = self._cluster_anchor_alias_set(cluster)
        if not event_anchors or not cluster_anchors:
            return False

        explicit_bridge = (
            (event_main in cluster_anchors)
            or (cluster_canonical in event_anchors)
            or bool(event_anchors.intersection(cluster_anchors))
        )
        return explicit_bridge

    def _build_event(
        self, source_id: Tuple[int, ...], idx: int, raw: dict
    ) -> NodeEvent:
        chapter_id = self._event_chapter_id(raw, source_id)
        alt_names, kinship_aliases = self._split_alt_names(
            list(raw.get("alt_names", []) or [])
        )
        raw_actions = raw.get("actions", "")
        return NodeEvent(
            source_id=source_id,
            chapter_id=chapter_id,
            main_name=raw.get("main_name", ""),
            alt_names=alt_names,
            kinship_aliases=kinship_aliases,
            classification=self._normalize_classification(
                raw.get("classification", "")
            ),
            actions=self._flatten_actions(raw_actions),
            event_idx=idx,
            action_entries=self._extract_action_entries(raw_actions, source_id),
            extraction_ids=list(raw.get("extraction_ids") or []),
            mention_source_ids=list(raw.get("mention_source_ids") or []),
        )

    async def _judge_candidate_async(self, event: NodeEvent, cand, cluster) -> dict:
        async with self._judge_semaphore:
            judge = await self.judge.verify_async(
                cluster=cluster,
                new_node={
                    "main_name": event.main_name,
                    "alt_names": event.alt_names,
                    "kinship_aliases": event.kinship_aliases,
                    "classification": event.classification,
                    "actions": action_entries_payload(event.action_entries),
                },
                source_id=event.source_id,
            )
        judge = LLMJudge._normalize_payload(judge)
        has_hard_conflict = self._judge_has_hard_conflict(judge)
        is_same = judge["is_same_entity"] and not has_hard_conflict
        passed_generic_guard = self._passes_generic_guard(event, cluster, cand)
        return {
            "candidate_cluster_id": cand.cluster_id,
            "profile_version": getattr(cluster, "profile_version", 0),
            "profile_source_ids": list(getattr(cluster, "profile_source_ids", [])),
            "candidate_canonical_name": cluster.canonical_name,
            "candidate_score": {
                "total": cand.total_score,
                "name": cand.name_score,
                "alias": cand.alias_score,
                "context": cand.context_score,
            },
            "judge": judge,
            "judge_hard_conflict": has_hard_conflict,
            "passed_generic_guard": passed_generic_guard,
            "is_same": is_same,
        }

    async def _verify_event_async(self, event: NodeEvent) -> VerificationDecision:
        active_clusters = self.cluster_manager.get_active_clusters()
        candidates = self.selector.select(event, active_clusters)
        return await self._verify_event_with_candidates_async(
            event=event,
            candidates=candidates,
            active_clusters=active_clusters,
        )

    async def _verify_event_with_candidates_async(
        self,
        event: NodeEvent,
        candidates,
        active_clusters,
    ) -> VerificationDecision:
        if not candidates:
            return VerificationDecision(
                accepted_cluster_id=None,
                candidates_checked=[],
                judge_traces=[],
                reason="no_candidates",
            )

        tasks = []
        effective_candidates = []
        effective_clusters = []
        for cand in candidates:
            cluster = active_clusters.get(cand.cluster_id)
            if cluster is None:
                continue
            effective_candidates.append(cand)
            effective_clusters.append(cluster)

        proposed = [candidate.cluster_id for candidate in candidates]
        if not effective_candidates:
            return VerificationDecision(
                proposed_cluster_ids=proposed,
                stop_reason="no_active_candidates",
                accepted_cluster_id=None,
                candidates_checked=[],
                judge_traces=[],
                reason="no_candidates",
            )

        # Hybrid mode:
        # 1) Judge top-1 first (fast short-circuit on accept).
        # 2) Judge remaining candidates only if top-1 did not pass.
        top_cand = effective_candidates[0]
        top_cluster = effective_clusters[0]
        top_trace = await self._judge_candidate_async(event, top_cand, top_cluster)
        judge_traces = [top_trace]
        accepted_options: List[dict] = []
        alias_hit_candidates = 0

        def _append_if_accepted(cand, trace):
            if not trace["is_same"] or not trace["passed_generic_guard"]:
                return
            cluster = active_clusters.get(cand.cluster_id)
            if cluster is None:
                return
            trace["passed_anchor_guard"] = self._passes_non_identical_event_anchor_guard(event, cluster)
            if not trace["passed_anchor_guard"]:
                return

            confidence = str(trace["judge"].get("confidence", ""))
            confidence_bonus = self._confidence_bonus(confidence)
            canonical_match = self._main_to_canonical_score(
                event.main_name,
                trace["candidate_canonical_name"],
            )
            alias_hit = self._event_main_hits_cluster_alias(event, cluster)
            if alias_hit:
                nonlocal_alias_hits[0] += 1

            accepted_options.append(
                {
                    "cluster_id": cand.cluster_id,
                    "candidate_score": cand.total_score,
                    "confidence_bonus": confidence_bonus,
                    "canonical_match": canonical_match,
                    "alias_hit": alias_hit,
                    "support": self._cluster_support(cluster),
                }
            )

        nonlocal_alias_hits = [0]
        _append_if_accepted(top_cand, top_trace)
        alias_hit_candidates = nonlocal_alias_hits[0]

        if accepted_options:
            option = accepted_options[0]
            canonical_weight = 0.08
            option["rank"] = (
                option["candidate_score"]
                + option["confidence_bonus"]
                + (canonical_weight * option["canonical_match"])
                + (0.02 if option["alias_hit"] else 0.0)
                + min(0.10, 0.01 * option["support"])
            )
            return VerificationDecision(
                accepted_cluster_id=option["cluster_id"],
                candidates_checked=effective_candidates[:1],
                proposed_cluster_ids=proposed,
                eligible_cluster_ids=[option["cluster_id"]],
                stop_reason="first_accepted",
                judge_traces=judge_traces,
                reason="judge_accept",
            )

        # Top-1 rejected -> judge remaining candidates in parallel.
        for cand, cluster in zip(effective_candidates[1:], effective_clusters[1:], strict=True):
            tasks.append(self._judge_candidate_async(event, cand, cluster))
        if tasks:
            rest_traces = await asyncio.gather(*tasks)
            judge_traces.extend(rest_traces)
            for cand, trace in zip(effective_candidates[1:], rest_traces, strict=True):
                _append_if_accepted(cand, trace)
            alias_hit_candidates = nonlocal_alias_hits[0]

        if accepted_options:
            for option in accepted_options:
                canonical_weight = 0.08
                # If multiple accepted clusters already mention this main_name as alias,
                # canonical lexical proximity becomes less reliable.
                if alias_hit_candidates >= 2 and option["alias_hit"]:
                    canonical_weight = 0.0

                option["rank"] = (
                    option["candidate_score"]
                    + option["confidence_bonus"]
                    + (canonical_weight * option["canonical_match"])
                    + (0.02 if option["alias_hit"] else 0.0)
                    + min(0.10, 0.01 * option["support"])
                )

            accepted_options.sort(
                key=lambda x: (-x["rank"], -x["support"], x["cluster_id"]),
            )
            best_cluster_id = accepted_options[0]["cluster_id"]
            return VerificationDecision(
                accepted_cluster_id=best_cluster_id,
                candidates_checked=effective_candidates,
                proposed_cluster_ids=proposed,
                eligible_cluster_ids=[t["candidate_cluster_id"] for t in judge_traces
                                      if t.get("passed_anchor_guard")],
                stop_reason="all_checked",
                judge_traces=judge_traces,
                reason="judge_accept",
            )

        checked = [
            cand for cand, trace in zip(effective_candidates, judge_traces, strict=True)
            if trace["judge"]["decision_status"] != "disabled"
        ]
        return VerificationDecision(
            accepted_cluster_id=None,
            candidates_checked=checked,
            judge_traces=judge_traces,
            reason="judge_reject_all" if checked else "judge_disabled",
            proposed_cluster_ids=proposed,
            stop_reason="all_checked" if checked else "judge_disabled",
        )

    async def _verify_events_batch_async(
        self, events: List[NodeEvent]
    ) -> List[VerificationDecision]:
        """
        Async batch verification for a set of events.

        Important: all events in the batch are verified against the same
        snapshot of active clusters, then decisions are applied afterwards.
        This matches the requested "compare async, then collect" scheme.
        """
        if not events:
            return []

        active_clusters_snapshot = self.cluster_manager.get_active_clusters()
        prepared = []
        for event in events:
            candidates = self.selector.select(event, active_clusters_snapshot)
            prepared.append((event, candidates))

        tasks = [
            self._verify_event_with_candidates_async(
                event=event,
                candidates=candidates,
                active_clusters=active_clusters_snapshot,
            )
            for event, candidates in prepared
        ]
        decisions = await asyncio.gather(*tasks)
        return decisions

    @staticmethod
    def _repair_new_node_payload(cluster) -> dict:
        return {
            "main_name": cluster.canonical_name,
            "alt_names": cluster.alt_names,
            "kinship_aliases": list(getattr(cluster, "kinship_aliases", [])),
            "classification": cluster.classification,
            "actions": action_entries_payload(cluster.actions[-12:]),
        }

    def _pick_merge_direction(self, a_root: str, b_root: str) -> tuple[str, str]:
        a = self.cluster_manager.clusters[a_root]
        b = self.cluster_manager.clusters[b_root]
        a_support = self._cluster_support(a)
        b_support = self._cluster_support(b)
        if b_support > a_support:
            return b_root, a_root
        if b_support < a_support:
            return a_root, b_root
        if b.first_seen_chapter is None or a.first_seen_chapter is None:
            return tuple(sorted([a_root, b_root]))
        if b.first_seen_chapter < a.first_seen_chapter:
            return b_root, a_root
        if b.first_seen_chapter > a.first_seen_chapter:
            return a_root, b_root
        return tuple(sorted([a_root, b_root]))  # deterministic fallback

    async def _judge_repair_candidate_async(
        self, iteration: int, cand: RepairCandidate
    ) -> dict:
        a_root = self.cluster_manager.resolve_cluster_id(cand.cluster_a_id)
        b_root = self.cluster_manager.resolve_cluster_id(cand.cluster_b_id)
        if a_root == b_root:
            return {"skip": True, "reason": "already_merged", "candidate": cand}
        ca = self.cluster_manager.clusters.get(a_root)
        cb = self.cluster_manager.clusters.get(b_root)
        if not ca or not cb or not ca.is_active or not cb.is_active:
            return {"skip": True, "reason": "inactive_cluster", "candidate": cand}
        if ca.classification != cb.classification:
            return {
                "skip": True,
                "reason": "classification_mismatch",
                "candidate": cand,
            }
        if self.repair_exact_name_only:
            name_a = normalize_text(ca.canonical_name)
            name_b = normalize_text(cb.canonical_name)
            if name_a != name_b:
                return {
                    "skip": True,
                    "reason": "hard_negative:repair_exact_name_only",
                    "candidate": cand,
                }
        hard_negative_reason = self._hard_negative_reason(ca, cb)
        if hard_negative_reason:
            return {"skip": True, "reason": hard_negative_reason, "candidate": cand}
        if not self._passes_non_identical_name_guard(ca, cb, cand):
            return {
                "skip": True,
                "reason": "hard_negative:non_identical_name_guard",
                "candidate": cand,
            }

        async with self._judge_semaphore:
            judge = await self.judge.verify_async(
                cluster=ca,
                new_node=self._repair_new_node_payload(cb),
                source_id=(cb.first_seen_chapter,) if cb.first_seen_chapter is not None else (),
            )

        judge = LLMJudge._normalize_payload(judge)
        return {
            "skip": False,
            "iteration": iteration,
            "a_root": a_root,
            "b_root": b_root,
            "candidate": cand,
            "judge": judge,
            "is_same": judge["is_same_entity"]
            and not self._judge_has_hard_conflict(judge),
        }

    async def _repair_iteration_async(self, iteration: int) -> int:
        candidates = self.cluster_manager.candidate_clusters_for_repair(
            top_k_per_cluster=max(5, self.top_k),
            min_total_score=0.34,
            max_token_bucket=70,
            max_pair_candidates=250,
        )
        if not candidates:
            append_jsonl(
                self.logs_path,
                {
                    "stage": "repair_iteration",
                    "iteration": iteration,
                    "candidates": 0,
                    "merges": 0,
                },
            )
            return 0

        tasks = [
            self._judge_repair_candidate_async(iteration, cand) for cand in candidates
        ]
        results = await asyncio.gather(*tasks)

        accepted = [
            r
            for r in results
            if not r["skip"]
            and r["is_same"]
            and self._passes_repair_acceptance_rules(r["candidate"])
        ]
        accepted.sort(
            key=lambda r: (
                r["candidate"].total_score,
                r["candidate"].mention_score,
                r["candidate"].name_score,
                r["candidate"].alias_score,
            ),
            reverse=True,
        )

        merges = 0
        for item in results:
            cand = item["candidate"]
            append_jsonl(
                self.logs_path,
                {
                    "stage": "repair_candidate",
                    "iteration": iteration,
                    "cluster_a": cand.cluster_a_id,
                    "cluster_b": cand.cluster_b_id,
                    "scores": {
                        "total": cand.total_score,
                        "name": cand.name_score,
                        "alias": cand.alias_score,
                        "mention": cand.mention_score,
                        "context": cand.context_score,
                    },
                    "skip": item.get("skip", False),
                    "skip_reason": item.get("reason"),
                    "judge": item.get("judge"),
                },
            )

        for item in accepted:
            a_root = self.cluster_manager.resolve_cluster_id(item["a_root"])
            b_root = self.cluster_manager.resolve_cluster_id(item["b_root"])
            if a_root == b_root:
                continue
            ca = self.cluster_manager.clusters.get(a_root)
            cb = self.cluster_manager.clusters.get(b_root)
            if not ca or not cb or not ca.is_active or not cb.is_active:
                continue
            if ca.classification != cb.classification:
                continue

            target_id, donor_id = self._pick_merge_direction(a_root, b_root)
            merged_into = self.cluster_manager.merge_clusters(target_id, donor_id)
            if merged_into == donor_id:
                continue
            merges += 1
            append_jsonl(
                self.logs_path,
                {
                    "stage": "repair_merge",
                    "iteration": iteration,
                    "target": target_id,
                    "donor": donor_id,
                    "merged_into": merged_into,
                    "candidate_scores": {
                        "total": item["candidate"].total_score,
                        "name": item["candidate"].name_score,
                        "alias": item["candidate"].alias_score,
                        "mention": item["candidate"].mention_score,
                        "context": item["candidate"].context_score,
                    },
                    "judge": item["judge"],
                },
            )

        append_jsonl(
            self.logs_path,
            {
                "stage": "repair_iteration",
                "iteration": iteration,
                "candidates": len(candidates),
                "accepted": len(accepted),
                "merges": merges,
            },
        )
        return merges

    async def _repair_to_convergence_async(
        self, max_iterations: int = 6
    ) -> tuple[int, int]:
        total_merges = 0
        iterations = 0
        for iteration in range(1, max_iterations + 1):
            iterations = iteration
            merges = await self._repair_iteration_async(iteration)
            total_merges += merges
            if merges and self.summary_interval:
                await self._update_profiles(f"repair_{iteration}")
            if merges == 0:
                break
        return total_merges, iterations

    def _to_book_graph(
        self, relations_by_source: Dict[Tuple[int, ...], List[dict]]
    ) -> BookGraph:
        all_nodes = AllBookNodes(nodes={}, names_list={})
        canonical_name_counter: Dict[str, int] = {}
        cluster_to_node_key: Dict[str, str] = {}

        def _unique_key_for_canonical(canonical_name: str, cluster_id: str) -> str:
            base = canonical_name or cluster_id
            if base not in all_nodes.nodes:
                return base
            canonical_name_counter[base] = canonical_name_counter.get(base, 1) + 1
            candidate = f"{base}__{cluster_id}"
            if candidate not in all_nodes.nodes:
                return candidate
            return f"{base}__{cluster_id}__{canonical_name_counter[base]}"

        def _safe_alias_map(alias: str, target_key: str) -> None:
            if not alias:
                return
            existing = all_nodes.names_list.get(alias)
            if existing is None or existing == target_key:
                all_nodes.names_list[alias] = target_key

        for cluster in self.cluster_manager.get_active_clusters().values():
            node = BookNode(
                main_name=cluster.canonical_name,
                classification=cluster.classification,
                alt_names=list(cluster.alt_names),
                actions=[Action(action=a, source_id=sid) for a, sid in cluster.actions],
                cluster_id=cluster.cluster_id,
                profile_summary=cluster.profile_summary,
                profile_version=cluster.profile_version,
                profile_source_ids=list(cluster.profile_source_ids),
                mention_source_ids=list(cluster.mention_source_ids),
            )
            node_key = _unique_key_for_canonical(node.main_name, cluster.cluster_id)
            cluster_to_node_key[cluster.cluster_id] = node_key
            all_nodes.nodes[node_key] = node
            _safe_alias_map(node.main_name, node_key)
            for alt in node.alt_names:
                _safe_alias_map(alt, node_key)
            if node_key != node.main_name:
                _safe_alias_map(f"{node.main_name}__{cluster.cluster_id}", node_key)
                _safe_alias_map(cluster.cluster_id, node_key)

        rel_graph, rewrite_report = EdgeRewriter(self.cluster_manager).rewrite_relations(
            relations_by_source,
            cluster_to_node_key=cluster_to_node_key,
        )
        for row in rewrite_report.get("dropped_relations", []):
            if isinstance(row, dict):
                append_jsonl(self.dropped_relations_log_path, row)
        append_jsonl(
            self.logs_path,
            {
                "stage": "relations_rewrite_metrics",
                "per_source_metrics": rewrite_report.get("per_source_metrics", {}),
                "dropped_relations_log_path": str(self.dropped_relations_log_path),
            },
        )
        return BookGraph(nodes=all_nodes, relationships=rel_graph)

    async def _update_profiles(self, reason: str) -> None:
        clusters = self.cluster_manager.get_active_clusters()
        characters = [c for c in clusters.values() if c.classification == "персонаж"]
        updated = await asyncio.gather(*[
            self.profile_service.update(c, self._completed_profile_sources)
            for c in characters
        ])
        checkpoint = self.logs_path.parent / "profile_checkpoints" / (
            f"{len(self._completed_profile_sources):04d}_{reason}.json"
        )
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_text(json.dumps({
            "completed_source_ids": sorted(self._completed_profile_sources),
            "clusters": {key: asdict(c) for key, c in clusters.items()},
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        append_jsonl(self.logs_path, {"stage": "profile_update", "reason": reason,
                     "completed_source_ids": sorted(self._completed_profile_sources),
                     "updated": sum(updated), "checkpoint": str(checkpoint)})

    def _validate_profile_boundaries(self, results: List[dict]) -> None:
        """Do not split chapter-aggregated aliases without source provenance."""
        if not results:
            raise ValueError("No extraction batches available for character profiles")
        seen: set[int] = set()
        for payload in results:
            ids = set(payload["_source_id"])
            if not ids or ids & seen or (seen and min(ids) <= max(seen)):
                raise ValueError("Profile mode requires ordered, non-overlapping chapter batches")
            remaining = self.summary_interval - len(seen) % self.summary_interval
            if len(ids) > remaining:
                raise ValueError(
                    "Extraction batch crosses a profile boundary. Use chapter batches "
                    "aligned with summary_interval; aggregated aliases cannot be safely split."
                )
            seen.update(ids)
        if self.max_files and seen != set(range(self.max_files)):
            raise ValueError("Incomplete extraction for the requested chapter range")

    async def run_async(self) -> BookGraph:
        results = load_results(self.results_dir, max_files=self.max_files, include_empty=True)
        ids = [sid for result in results for sid in result["_source_id"]]
        expected = self.expected_source_ids
        if expected is None and self.max_files:
            expected = set(range(self.max_files))
        if not ids or len(ids) != len(set(ids)) or (expected is not None and set(ids) != expected):
            raise ValueError(
                f"Incomplete extraction: missing={sorted((expected or set()) - set(ids))}, "
                f"unexpected={sorted(set(ids) - expected) if expected is not None else []}, "
                f"duplicate_count={len(ids) - len(set(ids))}"
            )
        if not (self.results_dir / "_extraction_coverage.json").exists():
            append_jsonl(self.logs_path, {
                "stage": "extraction_coverage", "status": "legacy_unverified_chunks",
                "source_ids": ids,
            })
        if self.summary_interval:
            self._validate_profile_boundaries(results)
        logger.info(
            "Loaded %s extraction result files from %s", len(results), self.results_dir
        )

        relations_by_source: Dict[Tuple[int, ...], List[dict]] = {}
        cumulative_expected_source_ids: set[int] = set()
        for payload in results:
            source_id = payload["_source_id"]
            nodes = payload.get("nodes", []) or []
            relations = payload.get("relations", []) or []
            relations_by_source[source_id] = relations
            expected_source_ids = {int(v) for v in source_id if isinstance(v, int)}
            extracted_source_ids = self._extract_source_ids_from_payload(payload)
            missing_in_extraction = sorted(expected_source_ids - extracted_source_ids)
            if self.strict_extraction_coverage and missing_in_extraction:
                raise RuntimeError(
                    "V2 extraction coverage gate failed: "
                    f"source_id={source_id}, missing={missing_in_extraction}, "
                    f"expected={sorted(expected_source_ids)}, extracted={sorted(extracted_source_ids)}"
                )

            events = [
                self._build_event(source_id, idx, raw_node)
                for idx, raw_node in enumerate(nodes)
            ]
            decisions = await self._verify_events_batch_async(events)

            for event, decision in zip(events, decisions, strict=True):
                if decision.accepted_cluster_id:
                    cid = self.cluster_manager.resolve_cluster_id(
                        decision.accepted_cluster_id
                    )
                    self.cluster_manager.attach_event(cid, event)
                    assigned = cid
                    action = "attach"
                else:
                    assigned = self.cluster_manager.create_cluster(event)
                    action = "create"

                append_jsonl(
                    self.logs_path,
                    {
                        "stage": "per_event",
                        "source_id": source_id,
                        "event_idx": event.event_idx,
                        "extraction_ids": event.extraction_ids,
                        "mention_source_ids": event.mention_source_ids,
                        "main_name": event.main_name,
                        "classification": event.classification,
                        "action": action,
                        "assigned_cluster_id": assigned,
                        "decision_reason": decision.reason,
                        "proposed_cluster_ids": decision.proposed_cluster_ids,
                        "checked_cluster_ids": [c.cluster_id for c in decision.candidates_checked],
                        "judge_attempts": sum(
                            t["judge"].get("attempts", 1) for t in decision.judge_traces
                        ),
                        "valid_cluster_ids": [
                            t["candidate_cluster_id"] for t in decision.judge_traces
                            if t["judge"]["decision_status"] not in {"disabled", "invalid"}
                        ],
                        "eligible_cluster_ids": decision.eligible_cluster_ids,
                        "selected_cluster_id": decision.accepted_cluster_id,
                        "stop_reason": decision.stop_reason,
                        "candidates_checked": [
                            {
                                "cluster_id": c.cluster_id,
                                "total": c.total_score,
                                "name": c.name_score,
                                "alias": c.alias_score,
                                "context": c.context_score,
                            }
                            for c in decision.candidates_checked
                        ],
                        "judge_traces": decision.judge_traces,
                    },
                )

            cumulative_expected_source_ids.update(expected_source_ids)
            self._completed_profile_sources.update(expected_source_ids)
            if (self.summary_interval and
                    len(self._completed_profile_sources) % self.summary_interval == 0):
                await self._update_profiles("chapter_boundary")
            graph_source_ids = self._extract_source_ids_from_clusters().union(
                self._extract_source_ids_from_relations_by_source(relations_by_source)
            )
            missing_current = sorted(expected_source_ids - graph_source_ids)
            missing_cumulative = sorted(
                cumulative_expected_source_ids - graph_source_ids
            )

            append_jsonl(
                self.logs_path,
                {
                    "stage": "batch_coverage",
                    "unresolved_mentions": payload.get("_unresolved_mentions", []),
                    "source_id": source_id,
                    "expected_source_ids_current": sorted(expected_source_ids),
                    "expected_source_ids_cumulative": sorted(
                        cumulative_expected_source_ids
                    ),
                    "extracted_source_ids_current": sorted(extracted_source_ids),
                    "missing_source_ids_in_extraction": missing_in_extraction,
                    "graph_source_ids_present": sorted(graph_source_ids),
                    "missing_source_ids_current": missing_current,
                    "missing_source_ids_cumulative": missing_cumulative,
                },
            )

            if self.strict_source_coverage and missing_current:
                raise RuntimeError(
                    "V2 source coverage gate failed: "
                    f"source_id={source_id}, missing_current={missing_current}"
                )

        if self.summary_interval:
            await self._update_profiles("before_repair")
        repair_merges = 0
        repair_iterations = 0
        if self.enable_bridge_merge:
            repair_merges, repair_iterations = await self._repair_to_convergence_async(
                max_iterations=6
            )

        graph = self._to_book_graph(relations_by_source)
        # Empty scenes are part of the processed range even without graph facts.
        graph.processed_source_ids = sorted(cumulative_expected_source_ids)
        FileManager.save_pickle(graph, self.output_path)
        logger.info(
            "v2 graph saved to %s (nodes=%s, relations=%s, repair_merges=%s, repair_iterations=%s)",
            self.output_path,
            len(graph.nodes.nodes),
            len(graph.relationships.relationships),
            repair_merges,
            repair_iterations,
        )
        return graph

    def run(self) -> BookGraph:
        with ThreadPoolExecutor(max_workers=self.judge_concurrency) as pool:
            with asyncio.Runner() as runner:
                runner.get_loop().set_default_executor(pool)
                return runner.run(self.run_async())
