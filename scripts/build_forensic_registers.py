"""Render complete audit inventories without treating model labels as confirmed bugs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def render(run: Path, audit: Path) -> dict[str, Any]:
    clusters = read(run / "clusters.json")
    active = {key: value for key, value in clusters.items() if not value["merged_into"]}
    events = read(audit / "events.json")
    pairs = read(audit / "pair_candidates.json")
    relations = read(audit / "relations.json")
    reviews = {path.stem: read(path) for path in (audit / "semantic_reviews").glob("*.json")}
    by_cluster: dict[str, list[dict]] = defaultdict(list)
    for event in events:
        by_cluster[event["final_cluster"]].append(event)
    validity = []
    for task, review in reviews.items():
        label = review.get("review", {}).get("verdict")
        allowed = {"merge_required", "keep_separate", "uncertain"} if review["kind"] == "pair" else {
            "mixed_entities", "wrong_type", "unsupported_facts", "no_confirmed_problem", "uncertain",
        }
        validity.append({"task_id": task, "valid_verdict": label in allowed,
                         "verified_quotes": review.get("verified_quote_count", 0),
                         "status": review["status"]})

    header = ["# Полный реестр нод", "",
              "Вердикты LLM — сигналы для разбора, а не эталонная разметка. Проверка буквальной цитаты не доказывает правильность её интерпретации.", ""]
    for key, node in active.items():
        review = reviews.get(f"node_{key}", {})
        answer = review.get("review", {})
        node_events = by_cluster[key]
        header += [f"## {key}: {node['canonical_name']}", "",
                   f"Класс: {node['classification']}. Действий: {len(node['actions'])}. Исходных записей: {len(node_events)}.", "",
                   "Aliases: " + "; ".join(node["alt_names"]) + ".", "",
                   f"Сигнал аудитора: **{answer.get('verdict', review.get('status', 'missing'))}**. {answer.get('reason', '')}", "",
                   "Строки назначения в merge_decisions.jsonl: " + ", ".join(str(e['log_line']) for e in node_events) + ".", "",
                   "Происхождение: " + "; ".join(item for e in node_events for item in e.get('raw_node', {}).get('extraction_ids', [])) + ".", "",
                   f"[Ответ аудитора и отрывки](semantic_reviews/node_{key}.json)", ""]
    (audit / "NODE_REGISTER.md").write_text("\n".join(header), encoding="utf-8")

    header = ["# Полный реестр подозрительных пар", "",
              "Совпадение имени — сигнал для проверки. merge_required ниже является предложением LLM, требующим проверки по источнику.", ""]
    pair_signals = []
    for index, pair in enumerate(pairs):
        a, b = pair["a"], pair["b"]
        review = reviews.get(f"pair_{index:04d}", {})
        answer = review.get("review", {})
        comparisons = []
        for event in by_cluster[a] + by_cluster[b]:
            other = b if event["final_cluster"] == a else a
            for judge in event["judge_traces"]:
                if judge["final_candidate_cluster"] == other:
                    comparisons.append({"line": event["log_line"], "is_same": judge["is_same"],
                                        "anchor_guard": judge["anchor_guard"], "decision": event["decision_reason"]})
        stage = ("Есть положительный judge, заблокированный anchor_guard"
                 if any(r["is_same"] and not r["anchor_guard"] for r in comparisons)
                 else "Проверить решение judge и применение/repair" if comparisons
                 else "Сохранённого прямого сравнения нет: проверить retrieval, первый принятый кандидат и появление в одном батче")
        pair_signals.append({**pair, "review_task": f"pair_{index:04d}", "comparisons": comparisons, "stage_to_investigate": stage})
        header += [f"## P{index:03d}: {pair['names'][0]} ({a}) / {pair['names'][1]} ({b})", "",
                   f"Общие имена: {pair['common']}. Одинаковый класс: {pair['class_equal']}.", "",
                   f"Сигнал: **{answer.get('verdict', review.get('status', 'missing'))}**. {answer.get('reason', '')}", "",
                   f"Этап: {stage}.", "",
                   "Сравнения: " + json.dumps(comparisons, ensure_ascii=False) + ".", "",
                   f"[Ответ и исходные отрывки](semantic_reviews/pair_{index:04d}.json)", ""]
    (audit / "PAIR_REGISTER.md").write_text("\n".join(header), encoding="utf-8")
    (audit / "pair_stage_signals.json").write_text(json.dumps(pair_signals, ensure_ascii=False, indent=2), encoding="utf-8")

    header = ["# Полный реестр входных отношений", "",
              "Несколько кандидатов endpoint означают неоднозначность разрешения имени, а не автоматически ошибочное отношение.", "",
              "| Батч / запись | Отношение | Неоднозначные endpoint | Несовпадение класса |",
              "|---|---|---|---|"]
    for row in relations:
        raw = row["raw"]
        ambiguous = [side for side, e in row["endpoints"].items() if len(e["candidates"]) > 1]
        mismatched = [side for side, e in row["endpoints"].items() if e["class_mismatch"]]
        desc = f"{raw['source_node_id']} → {raw['type']} → {raw['target_node_id']}".replace("|", "/")
        header.append(f"| {row['batch']} / {row['relation_idx']} | {desc} | {', '.join(ambiguous)} | {', '.join(mismatched)} |")
    header += ["", "Полные descriptions, кандидаты и выбранные ноды: [relations.json](relations.json)."]
    (audit / "RELATION_REGISTER.md").write_text("\n".join(header), encoding="utf-8")
    result = {"nodes": len(active), "pairs": len(pairs), "input_relations": len(relations),
              "review_count": len(reviews), "review_errors": sum(r["status"] == "error" for r in validity),
              "invalid_review_verdicts": [r for r in validity if not r["valid_verdict"]],
              "reviews_without_verified_quotes": sum(r["verified_quotes"] == 0 for r in validity),
              "labels": dict(Counter(f"{r['kind']}:{r.get('review', {}).get('verdict', r['status'])}" for r in reviews.values()))}
    (audit / "review_coverage.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    result = render(args.run, args.audit)
    print(json.dumps({key: value for key, value in result.items() if key != "labels"}))
