"""Render reviewed offline cases and complete diagnostic inventories into ideas/."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from typing import Any


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def esc(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def render(run: Path, audit: Path) -> None:
    clusters = read(run / "clusters.json")
    events = read(audit / "incremental_complete/events.json")
    repairs = read(audit / "incremental_complete/repairs.json")
    baseline = read(audit / "baseline_complete/events.json")
    before = {(tuple(t["source_id"]), t["event_idx"]): t for t in baseline}
    pairs = read(audit / "incremental_complete/pair_candidates.json")
    node_count = sum(not c["merged_into"] for c in clusters.values())
    chapters = {c["source_id"]: c["text"] for c in read(run / "chapters.json")}
    with (audit / "reviewed_cases.tsv").open(encoding="utf-8", newline="") as stream:
        cases = list(csv.DictReader(stream, delimiter="\t"))
    with (audit / "pair_reviews.tsv").open(encoding="utf-8", newline="") as stream:
        pair_reviews = {int(row["number"]): row for row in csv.DictReader(stream, delimiter="\t")}
    index: dict[str, list[str]] = defaultdict(list)
    book = ["# Поэпизодный разбор склеек и пропущенных объединений", "",
            "Основной объект — incremental_complete; сопоставление с baseline_complete выполнено по исходным событиям, не по сходству ID. Номера source_id начинаются с нуля. Индексы nodes в JSON — с нуля, строки журналов — с единицы.", "",
            "Случаи пересекаются: одна загрязнённая нода может участвовать в нескольких эпизодах. Число карточек нельзя считать числом независимых ошибок. Вердикты «вероятно», «кандидат» и «не объединять» не являются подтверждёнными missed merges.", "",
            "Полные действия и profiles: clusters.json исходного прогона; все входы, candidate scores и решения: incremental_complete/events.json; восстановленные состояния до repair: incremental_complete/repairs.json. Цитаты ниже автоматически отобраны по явно заданным источникам/фрагментам; при отсутствии совпадения это указано.", ""]
    registry = []
    for case in cases:
        cids = [f"c{int(x):06d}" for x in case["clusters"].split(",")]
        for cid in cids:
            assert cid in clusters, cid
            index[cid].append(case["id"])
        case_events = [t for t in events if t["final_cluster"] in cids]
        case_repairs = [t for t in repairs if t["final_cluster"] in cids]
        bmap: dict[str, set[str]] = defaultdict(set)
        for t in case_events:
            bmap[t["final_cluster"]].add(before[(tuple(t["source_id"]), t["event_idx"])]["final_cluster"])
        case["cluster_ids"] = cids
        case["baseline_clusters"] = {k: sorted(v) for k, v in bmap.items()}
        case["event_log_lines"] = [t["log_line"] for t in case_events]
        case["repair_log_lines"] = [t["log_line"] for t in case_repairs]
        book += [f"## {case['id']}. {case['title']}", "", f"**Вердикт:** {case['verdict']}. **Этап:** {case['stage']}.", "", case["analysis"], "",
                 "| Нода | Класс | Действий | Главы | Соответствующие кластеры baseline |",
                 "|---|---|---:|---|---|"]
        for cid in cids:
            c = clusters[cid]
            sources = sorted({s for _, ss in c["actions"] for s in ss})
            book.append(f"| {cid}: {esc(c['canonical_name'])} | {c['classification']} | {len(c['actions'])} | {sources} | {', '.join(sorted(bmap.get(cid, [])))} |")
        book += ["", "**Исходный текст:**", ""]
        quotes = []
        for query in case["sources"].split(";"):
            sid, token = query.split(":", 1)
            matches = [p.strip() for p in chapters[int(sid)].split("\n\n") if token.casefold() in p.casefold()]
            if matches:
                for para in matches[:2]:
                    quotes.append({"source_id": int(sid), "query": token, "text": para})
                    book.append(f"> source_id={sid}: {para.replace(chr(10), ' ')}")
                    book.append("")
            else:
                book += [f"Поиск «{token}» в source_id={sid} не дал буквального совпадения; см. действия и полный текст. Это не доказательство отсутствия сущности.", ""]
        case["source_excerpts"] = quotes
        book += ["**Трассировка решений:**", "",
                 "| Строка merge_decisions | Batch / event | Вход → исходное назначение → финал | Решение и проверки |",
                 "|---:|---|---|---|"]
        for t in case_events:
            positive_blocked = [j for j in t["judge_traces"] if j["is_same"] and (not j["passed_generic_guard"] or not j["anchor_guard"])]
            different_attach = t["action"] == "attach" and any(j["candidate_cluster_id"] == t["assigned_cluster_id"] and j["candidate_canonical_name"].casefold() != t["main_name"].casefold() for j in t["judge_traces"])
            if not (t["action"] == "create" or positive_blocked or different_attach):
                continue
            decisions = []
            for j in t["judge_traces"]:
                decisions.append(f"{j['candidate_cluster_id']} {j['candidate_canonical_name']}: same={j['is_same']}, generic={j['passed_generic_guard']}, anchor={j['anchor_guard']}")
            desc = t["decision_reason"] + ("; " + "; ".join(decisions) if decisions else "; LLM не вызывался")
            book.append(f"| {t['log_line']} | {t['batch']} / {t['event_idx']} | {esc(t['main_name'])} → {t['assigned_cluster_id']} → {t['final_cluster']} | {esc(desc)} |")
        if case_repairs:
            book += ["", "Repair: " + "; ".join(f"строка {t['log_line']}: {t['donor']} → {t['target']} (проход {t['iteration']})" for t in case_repairs) + ".", ""]
        registry.append(case)

    (audit / "CASEBOOK.md").write_text("\n".join(book) + "\n", encoding="utf-8")
    (audit / "reviewed_cases.json").write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    inventory = ["# Полный реестр активных нод", "", f"Все {node_count} нод нового графа. Отсутствие карточки означает отсутствие установленной проблемы в этом аудите, а не доказанную семантическую корректность каждого факта.", "",
                 "| ID | Имя | Класс | Действия | Source IDs | Aliases | Карточки |", "|---|---|---|---:|---|---|---|"]
    for cid, node in clusters.items():
        if node["merged_into"]:
            continue
        inventory.append(f"| {cid} | {esc(node['canonical_name'])} | {node['classification']} | {len(node['actions'])} | {sorted({s for _, ss in node['actions'] for s in ss})} | {esc(', '.join(node['alt_names']))} | {', '.join(index[cid])} |")
    (audit / "NODE_REGISTER.md").write_text("\n".join(inventory) + "\n", encoding="utf-8")

    pairbook = ["# Все сигналы парных дублей/коллизий", "", f"Проверено пар: {len(pairs)}. Сигнал: пересечение нормализованных main_name/aliases либо сходство main_name ≥0,82. Порог используется только для поиска кандидатов аудита, не меняет production merge и не служит вердиктом. Семантические кандидаты без похожих имён добавлены отдельно в CASEBOOK.", ""]
    uncovered = []
    for i, pair in enumerate(pairs, 1):
        a, b = pair["a"], pair["b"]
        related = sorted(set(index[a]) & set(index[b]))
        review = pair_reviews.get(i)
        if not related and not review:
            uncovered.append({"number": i, **pair})
        direct = []
        for t in events:
            if t["final_cluster"] not in (a, b):
                continue
            other = b if t["final_cluster"] == a else a
            for j in t["judge_traces"]:
                if j["final_candidate_cluster"] == other:
                    direct.append(f"строка {t['log_line']}: {t['main_name']} → {j['candidate_canonical_name']}, same={j['is_same']}, generic={j['passed_generic_guard']}, anchor={j['anchor_guard']}; выбран {t['assigned_cluster_id']}")
        pairbook += [f"## P{i:03d}. {pair['names'][0]} ({a}) / {pair['names'][1]} ({b})", "",
                     f"Общие имена: {pair['common']}; сходство основных имён {pair['fuzzy']}; классы: {clusters[a]['classification']} / {clusters[b]['classification']}.", "",
                     "Разбор: " + (review["verdict"] + ". " + review["note"] if review else ", ".join(related) if related else "требуется индивидуальная проверка") + ".", "",
                     "Прямые сравнения в журнале: " + ("; ".join(direct) if direct else "не обнаружены между этими финальными группами. Это не доказывает, что LLM никогда не видел похожее упоминание; кандидаты ограничены top-k и классом.") + "", ""]
    (audit / "PAIR_REGISTER.md").write_text("\n".join(pairbook), encoding="utf-8")
    (audit / "pairs_without_joint_case.json").write_text(json.dumps(uncovered, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"cases": len(cases), "nodes": sum(not c["merged_into"] for c in clusters.values()), "pairs": len(pairs), "pairs_without_joint_case": len(uncovered), "casebook_lines": len(book)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    render(args.run, args.audit)
