"""Render graph hints from a frozen selection, without rerunning retrieval."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Iterable

from src.agent.services.text_search import _stem, excerpt, query_words

Row = dict[str, Any]
Snapshot = dict[str, list[Row]]
_WORD = re.compile(r"[^\W\d_]+")
# Retain the previous action budget, but spend it after ranking.
_ACTION_LIMIT = 2
_ACTION_CHARS = 180


def _index(rows: Iterable[Row], field: str) -> dict[str, Row]:
    """Never use a name or overwrite a conflicting record with the same ID."""
    result: dict[str, Row] = {}
    ambiguous: set[str] = set()
    for row in rows:
        key = row.get(field)
        if not key:
            continue
        if key in result and row != result[key]:
            ambiguous.add(key)
        result[key] = row
    for key in ambiguous:
        del result[key]
    return result


def _terms(text: str) -> set[str]:
    return {_stem(word) for word in query_words(text)}


def _block(row: Row) -> int | None:
    for key in ("chapter_id", "source_id"):
        if type(row.get(key)) is int:
            return row[key]
    refs = {
        ref["source_id"] for ref in (row.get("evidence_refs") or [])
        if isinstance(ref, dict) and type(ref.get("source_id")) is int
    }
    return next(iter(refs)) if len(refs) == 1 else None


def _best_excerpt(text: str, terms: set[str], people: set[str]) -> tuple[str, bool]:
    """Find a bounded, contiguous window showing as many query terms as possible."""
    if len(text) <= _ACTION_CHARS:
        return text, False
    wanted = terms | people
    matches = [
        match for match in _WORD.finditer(text)
        if _stem(match.group().lower()) in wanted
    ]
    best = text[:_ACTION_CHARS]
    score = (-1, -1)
    for match in matches:
        # Consider a centered hit and a window starting at the hit. The latter
        # can retain two mentions near opposite ends of a long passage.
        for center in (match.start(), match.start() + _ACTION_CHARS // 2):
            window = excerpt(text, center, _ACTION_CHARS)[2]
            words = _terms(window)
            value = (len(terms & words), len(people & words))
            if value > score:
                score = value
                best = window
    return best, True


def _actions(
    row: Row, terms: set[str], people: set[str], blocks: set[int],
) -> list[str]:
    ranked = []
    for action in row.get("actions_by_chapter") or []:
        text = str(action.get("summary") or "").strip()
        if not text:
            continue
        words = _terms(text)
        block = _block(action)
        score = (len(terms & words), len(people & words), block in blocks)
        ranked.append((score, block, text))
    ranked.sort(key=lambda item: item[0], reverse=True)
    lines = []
    for _, block, text in ranked[:_ACTION_LIMIT]:
        snippet, clipped = _best_excerpt(text, terms, people)
        label = f"Блок {block}" if block is not None else "Блок неизвестен"
        lines.append(f"{label} · {'обрезано' if clipped else 'целиком'} · {snippet}")
    if len(ranked) > len(lines):
        lines.append(f"За лимитом действий по блокам осталось {len(ranked) - len(lines)}.")
    return lines


def _entity(
    selected: Row, merged: Row, index: Row,
    terms: set[str], people: set[str], blocks: set[int], alias_terms: set[str],
) -> str:
    name = selected.get("main_name") or merged.get("main_name") or "Без имени"
    eid = selected.get("entity_id") or "не указан"
    lines = [f"Кандидат {name} · ID сущности {eid}"]
    if not selected.get("entity_id"):
        lines = [
            f"Локальная подсказка {name} · ID сущности не указан · "
            "связь с другими записями не установлена"
        ]
    elif not merged:
        lines.append("Нет однозначной записи entities_merged по ID.")
    aliases = list(dict.fromkeys(merged.get("alt_names") or selected.get("alt_names") or []))
    extra = [
        a for a in index.get("aliases") or selected.get("aliases") or [] if a not in aliases
    ]
    omitted = 0
    for origin, variants in (("entities_merged", aliases), ("индекса", extra)):
        relevant = [a for a in variants if _terms(a) & alias_terms]
        omitted += len(variants) - len(relevant)
        if relevant:
            lines.append(f"Варианты из {origin}, не проверены · " + ", ".join(relevant))
    if omitted:
        lines.append(f"Прочих вариантов имени опущено · {omitted}")
    chapters = merged.get("chapter_ids") or selected.get("chapters") or index.get("chapters")
    if chapters:
        lines.append("Блоки графа · " + ", ".join(map(str, chapters)))
    # Repeating the owner's name is weak evidence when the question also
    # names a specific incident or a second participant.
    owner = _terms(name)
    details = _actions(merged or selected, terms - owner or terms, people - owner, blocks)
    if not details:
        profile = (merged.get("profile_summary") or index.get("profile_summary")
                   or selected.get("profile_summary"))
        if not profile:
            profile = (
                merged.get("summary") if merged
                else index.get("summary") or selected.get("summary")
            )
        if isinstance(profile, str) and profile.strip():
            text, clipped = _best_excerpt(profile, terms, people)
            details.append(f"Профиль графа{' (обрезано)' if clipped else ''} · {text}")
        else:
            details.append("Нет описания действий.")
    return "\n".join(lines + details)


def _relation(
    edge: Row, entities: dict[str, Row], owners: dict[str, set[str]],
) -> str:
    rid = edge.get("relation_id") or "не указан"
    block = _block(edge)
    label = f"Блок {block}" if block is not None else "Блок неизвестен"
    description = str(edge.get("description") or "").strip()
    signals = []
    endpoints = []
    for side in ("source", "target"):
        name = str(edge.get(f"{side}_entity") or "").strip()
        eid = edge.get(f"{side}_entity_id")
        if eid:
            endpoints.append(f"{name or 'Без имени'} (ID сущности {eid})")
            if name and eid not in owners.get(name.casefold(), set()):
                signals.append("имя и ID не согласованы")
            if eid not in entities:
                signals.append("ID отсутствует в снимке")
        else:
            matches = owners.get(name.casefold(), set())
            ambiguous = f", неоднозначно ({len(matches)})" if len(matches) > 1 else ""
            endpoints.append(f"{name or 'Без имени'} (без ID{ambiguous})")
    if edge.get("chapter_id") is not None and edge.get("source_id") not in (None, block):
        signals.append("расходятся номера блоков")
    flags = ("conflict", "conflict_flags", "hard_conflict_flags", "direction_conflict")
    if any(row.get(k) for row in (edge, edge.get("metadata") or {}) for k in flags):
        signals.append("конфликт отмечен в графе")
    # Word order alone cannot establish semantic roles. Use it as a warning
    # only, keeping the raw type and description available for verification.
    positions = [
        description.casefold().find(str(edge.get(f"{side}_entity") or "").casefold())
        for side in ("source", "target")
    ]
    if -1 in positions:
        signals.append("имя конца не найдено дословно в описании")
    elif positions[1] < positions[0]:
        signals.append("порядок имён в описании обратный")
    warning = " · проверить возможное расхождение — " + ", ".join(signals) if signals else ""
    return (
        f"ID связи {rid} · {label} · концы {' / '.join(endpoints)}\n"
        f"Тип {edge.get('type') or 'не указан'} · {description or 'Нет описания.'}{warning}"
    )


def graph_context(
    question: str, selected_items: list[Row] | Row, snapshot: Snapshot,
    hints: Row | None = None,
) -> dict[str, str]:
    """Live and replay share the same projection. Input rows stay immutable."""
    hints = hints or {}
    if isinstance(selected_items, list):
        selected, edges = selected_items, []
    else:
        selected = selected_items.get("entities") or []
        edges = selected_items.get("relations") or []
    entities = _index(snapshot.get("entities_merged", []), "entity_id")
    index = _index(snapshot.get("entity_chapter_index", []), "entity_id")
    terms = _terms(question)
    alias_terms = terms | _terms(" ".join(hints.get("entity_name_tokens") or []))
    participants = [row.get("main_name") or "" for row in selected if row.get("entity_id")]
    people = _terms(" ".join(participants + list(hints.get("entity_names") or [])))
    blocks = set(hints.get("source_ids") or hints.get("chapter_ids") or [])
    cards = [
        _entity(row, entities.get(row.get("entity_id"), {}), index.get(row.get("entity_id"), {}),
                terms, people, blocks, alias_terms)
        for row in selected
    ]
    links = []
    if edges:
        relations = _index(snapshot.get("relations_merged", []), "relation_id")
        owners: dict[str, set[str]] = defaultdict(set)
        for eid, row in entities.items():
            for name in [row.get("main_name"), *(row.get("alt_names") or [])]:
                if name:
                    owners[name.casefold()].add(eid)
        for edge in edges:
            original = relations.get(edge.get("relation_id"))
            resolved = {**edge, **(original or {})}
            if original and any(
                edge.get(field) and edge.get(field) != original.get(field)
                for field in ("source_entity", "target_entity", "type")
            ):
                resolved["conflict"] = True
            links.append(_relation(resolved, entities, owners))
    return {
        "entities_text": (
            "Подсказки графа. Сверяй тождество и действия с книгой.\n" + "\n***\n".join(cards)
            if cards else ""
        ),
        "relations_text": (
            "Связи графа. Порядок концов не определяет роли. Сверяй с текстом книги.\n"
            + "\n***\n".join(links) if links else ""
        ),
    }
