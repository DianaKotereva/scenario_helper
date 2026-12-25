"""Build controlled narrative variants from the same retrieved book text."""
from __future__ import annotations

from collections import defaultdict
from itertools import zip_longest
from typing import Any

from src.agent.services.search_experiment import terms


def ordered_readings(user: str, book: dict[int, str]) -> str:
    """Reorder full reads only. Leave all previews and graph hints in place."""
    labels = {c: f"==== Блок {c} ====\n{text}" for c, text in book.items()}
    cursor = 0
    result = []
    for source, target in zip(labels.values(), sorted(labels)):
        if user.count(source) != 1:
            raise ValueError("Missing or repeated full read")
        offset = user.index(source, cursor)
        result.extend((user[cursor:offset], labels[target]))
        cursor = offset + len(source)
    return "".join(result) + user[cursor:]


def graph_hints(
    question: str, blocks: list[int], entities: list[dict[str, Any]],
    relations: list[dict[str, Any]], limit: int = 2800,
) -> dict[int, str]:
    """Alternate complete action and relation rows, scoped to read blocks.

    Only the action in this block is exposed, never global biographies or
    alias lists collected from other chapters.
    """
    actions: dict[int, list[str]] = defaultdict(list)
    edges: dict[int, list[str]] = defaultdict(list)
    allowed = set(blocks)
    for entity in entities:
        if entity["classification"] != "персонаж":
            continue
        for action in entity.get("actions_by_chapter") or []:
            c = action["chapter_id"]
            if c in allowed:
                actions[c].append(
                    f"[{entity['entity_id']}] {entity['main_name']} — "
                    f"{action['summary']}"
                )
    for row in relations:
        c = row["chapter_id"]
        if c in allowed:
            edges[c].append(
                f"{row['source_entity']} → {row['target_entity']} — "
                f"{row['description']}"
            )
    words = terms(question)

    def ranked(lines: list[str]) -> list[str]:
        return sorted(dict.fromkeys(lines), key=lambda s: -len(words & terms(s)))

    result = {}
    for c in blocks:
        used = 0
        lines = []
        for pair in zip_longest(ranked(actions[c]), ranked(edges[c])):
            for line in pair:
                if line and used + len(line) + bool(lines) <= limit:
                    used += len(line) + bool(lines)
                    lines.append(line)
        result[c] = "\n".join(lines)
    return result


def supplement(user: str, label: str, content: str) -> str:
    if not content.strip():
        raise ValueError("Empty experimental supplement")
    return f"{user}\n\n{label} (подсказки, сверь с текстом книги)\n{content}"
