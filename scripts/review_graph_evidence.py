"""Source-grounded review of every node and every audit candidate pair.

Model suggestions are not gold labels. Requests and responses remain reproducible.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import sys
from uuid import uuid4
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.output_parsers import JsonOutputParser
from src.llm_core.llm_prompt_base import LLMBase
from tools.preprocess_book.services.extraction_trace import extraction_context
from tools.preprocess_book.utils.llm_factory import create_llm


REVIEW_PROMPT = """Ты независимый аудитор графа художественной книги. Рассматривай
ТОЛЬКО приложенные факты и исходные отрывки, без знания произведения извне.
Факты графа могут быть ошибочны. Summary не является доказательством.
Для одной ноды ищи смешение разных персонажей, приписанные чужие действия,
ошибочную классификацию, выдуманные aliases и подмену упоминания событием.
Для пары реши, требуется ли объединение. Одно имя, общий титул, совместное
действие и одинаковая классификация не доказывают тождество. Разные поколения
или два участника одной сцены могут иметь одно имя. Варианты написания,
переименование и прямо указанные альтернативные имена могут доказывать тождество.
Отрывки неполны: отсутствие доказательства в выборке не доказывает отсутствие
факта в книге. Не выноси уверенный вердикт без буквальных цитат.
Верни JSON:
{"verdict": "mixed_entities|wrong_type|unsupported_facts|no_confirmed_problem|merge_required|keep_separate|uncertain",
 "reason": "подробное обоснование по-русски",
 "evidence": [{"source_id": 0, "quote": "точная непрерывная цитата из source_excerpts", "supports": "что доказывает"}],
 "affected_names": [], "needs_more_context": false}.
Для пары используй только merge_required/keep_separate/uncertain.
no_confirmed_problem означает лишь отсутствие подтверждённой проблемы в доступных данных.
"""


class GraphEvidenceReview(LLMBase):
    requires_extraction_trace = True

    def make_user_prompt(self, **kwargs: Any) -> dict[str, Any]:
        return {"messages": [("user", json.dumps(kwargs, ensure_ascii=False))]}


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def excerpts(nodes: list[dict], chapters: dict[int, str]) -> list[dict]:
    """Bound reviewer context, disclose coverage, preserve exact source offsets."""
    names = list(dict.fromkeys(
        name for node in nodes for name in [node["canonical_name"]] + node["alt_names"]
        if len(name) >= 3
    ))
    sources = sorted({sid for node in nodes for _, ids in node["actions"] for sid in ids})
    by_source: dict[int, list[dict]] = {}
    for sid in sources:
        text = chapters.get(sid, "")
        windows: list[tuple[int, int]] = []
        pattern = "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
        for match in re.finditer(pattern, text, flags=re.IGNORECASE) if pattern else []:
            left, right = max(0, match.start() - 450), min(len(text), match.end() + 650)
            if any(left <= old_right and right >= old_left for old_left, old_right in windows):
                continue
            windows.append((left, right))
            if len(windows) == 3:
                break
        by_source[sid] = [{"source_id": sid, "start": a, "end": b, "text": text[a:b]} for a, b in windows]
    # Round-robin chapters so a long biography is not reviewed only from its beginning.
    return [by_source[sid][index] for index in range(3) for sid in sources
            if index < len(by_source[sid])][:18]


async def run(args: argparse.Namespace) -> None:
    os.environ["PREPROCESS_LLM_TRACE_DIR"] = str(args.run / "semantic_review_traces")
    chapters = {row["source_id"]: row["text"] for row in read(args.run / "chapters.json")}
    clusters = read(args.run / "clusters.json")
    active = {key: node for key, node in clusters.items() if not node["merged_into"]}
    pairs = read(args.audit / "pair_candidates.json")
    tasks = [(f"node_{key}", "node", [key]) for key in active]
    tasks += [(f"pair_{i:04d}", "pair", [pair["a"], pair["b"]]) for i, pair in enumerate(pairs)]
    reviewer = GraphEvidenceReview(create_llm(llm_type="deepseek"), REVIEW_PROMPT, JsonOutputParser())
    semaphore = asyncio.Semaphore(args.concurrency)
    output = args.audit / "semantic_reviews"
    output.mkdir(parents=True, exist_ok=True)

    async def one(task: tuple[str, str, list[str]]) -> None:
        task_id, kind, ids = task
        path = output / f"{task_id}.json"
        if path.exists():
            if read(path).get("status") != "error":
                return
            history = output / "error_attempts"
            history.mkdir(exist_ok=True)
            (history / f"{task_id}_{uuid4().hex}.json").write_bytes(path.read_bytes())
        nodes = [active[key] for key in ids]
        source_excerpts = excerpts(nodes, chapters)
        payload = {"kind": kind, "nodes": [
            {key: node[key] for key in ("cluster_id", "canonical_name", "alt_names", "classification", "actions")}
            for node in nodes], "source_excerpts": source_excerpts,
            "coverage": "Up to 18 excerpts; omitted context is not negative evidence."}
        context = extraction_context.set({"stage": "semantic_audit", "task_id": task_id})
        try:
            async with semaphore:
                answer = await reviewer.ainvoke(**payload)
            checked = []
            for evidence in answer.get("evidence", []):
                quote = evidence.get("quote", "")
                valid = bool(quote) and any(
                    e["source_id"] == evidence.get("source_id") and quote in e["text"]
                    for e in source_excerpts
                )
                checked.append(dict(evidence, quote_verified=valid))
            answer["evidence"] = checked
            result = {"task_id": task_id, "kind": kind, "cluster_ids": ids,
                      "review": answer, "verified_quote_count": sum(e["quote_verified"] for e in checked),
                      "status": "model_suggestion", "excerpts": source_excerpts}
        except Exception as exc:
            result = {"task_id": task_id, "kind": kind, "cluster_ids": ids,
                      "status": "error", "error": str(exc)}
        finally:
            extraction_context.reset(context)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    await asyncio.gather(*(one(task) for task in tasks))
    print(json.dumps({"expected": len(tasks), "saved": len(list(output.glob('*.json')))}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=200)
    asyncio.run(run(parser.parse_args()))
