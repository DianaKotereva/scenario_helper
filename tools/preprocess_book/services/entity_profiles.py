"""Versioned character profiles derived from accumulated extraction evidence."""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from tools.preprocess_book.make_graph.v2_io import append_jsonl
from tools.preprocess_book.make_graph.v2_models import EntityCluster


PROFILE_PROMPT = """Составь накопленный фактологический профиль персонажа для проверки тождества.
Используй только переданные факты экстракции, учитывая указанные источники и порядок глав.
Сохрани различающие признаки, родство, роли, имена и изменения во времени.
Предыдущий профиль — вспомогательный пересказ, а не независимое доказательство.
Сверь его со всеми приложенными фактами; исправь неподтверждённые утверждения.
Не превращай предположения, чужую речь и отрицания в утверждённые события.
Не делай вывод о разных людях только из изменения роли или местоположения.
Если факты противоречат друг другу, явно сохрани неопределённость.
Пиши на языке фактов. Ответ: только текст профиля, без JSON и вводных фраз.
"""


def profile_evidence(cluster: EntityCluster) -> dict[str, Any]:
    return {
        "main_name": cluster.canonical_name,
        "alt_names": cluster.alt_names,
        "kinship_aliases": cluster.kinship_aliases,
        "classification": cluster.classification,
        "facts": [{"text": text, "source_ids": list(sids)} for text, sids in cluster.actions],
    }


def evidence_fingerprint(cluster: EntityCluster) -> str:
    data = json.dumps(profile_evidence(cluster), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


class EntityProfileService:
    def __init__(self, llm: Any, semaphore: asyncio.Semaphore, trace_path: Path) -> None:
        self.llm = llm
        self.semaphore = semaphore
        self.trace_path = trace_path

    async def update(self, cluster: EntityCluster, completed_sources: set[int]) -> bool:
        fingerprint = evidence_fingerprint(cluster)
        if cluster.profile_summary and cluster.profile_fingerprint == fingerprint:
            return False
        sources = sorted({sid for _, ids in cluster.actions for sid in ids})
        if not set(sources).issubset(completed_sources):
            raise ValueError("Profile evidence contains unprocessed sources")
        payload = profile_evidence(cluster)
        payload["previous_profile"] = cluster.profile_summary
        payload["completed_source_ids"] = sorted(completed_sources)
        row = dict(cluster_id=cluster.cluster_id, previous_version=cluster.profile_version,
                   input=payload, fingerprint=fingerprint)
        try:
            async with self.semaphore:
                response = await self.llm.ainvoke([
                    SystemMessage(content=PROFILE_PROMPT),
                    HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
                ])
            summary = response.content
            if not isinstance(summary, str) or not summary.strip():
                raise ValueError("Empty/non-text entity profile response")
        except Exception as exc:
            append_jsonl(self.trace_path, {**row, "status": "error", "error_type": type(exc).__name__})
            raise
        cluster.profile_summary = summary.strip()
        cluster.profile_version += 1
        cluster.profile_fingerprint = fingerprint
        cluster.profile_source_ids = sources
        append_jsonl(self.trace_path, {**row, "status": "ok", "version": cluster.profile_version,
                                     "output": cluster.profile_summary,
                                     "usage": getattr(response, "usage_metadata", None)})
        return True
