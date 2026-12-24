"""Repack only retrieved book passages, retaining offsets and graph hints."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from src.agent.services.text_search import _stem, query_words

Row = dict[str, Any]
Interval = tuple[int, int]
_GRAPH = {"deterministic_graph_expand", "deterministic_entity_search"}


def _merge(intervals: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(b, merged[-1][1])
        else:
            merged.append((a, b))
    return merged


def _expand(text: str, a: int, b: int, radius: int) -> Interval:
    """Include neighbouring turns. Stop at a paragraph boundary if possible."""
    left, right = max(0, a - radius), min(len(text), b + radius)
    start = text.rfind("\n", max(0, left - radius), left)
    end = text.find("\n", right, right + radius)
    return (start + 1 if start >= 0 else left,
            end if end >= 0 else right)


def _collect(
    observations: list[Row], book: dict[int, str], trace: list[Row],
) -> tuple[dict[int, list[Interval]], dict[int, int]]:
    found: dict[int, list[Interval]] = defaultdict(list)
    fetched: dict[int, int] = {}
    for obs in observations:
        name = obs.get("tool_name")
        rows = obs.get("selected_items") or []
        if name in {"chapter_fetch", "chapter_lookup"}:
            body = (obs.get("context") or {}).get("chapters_text", "")
            for row in rows:
                cid = row.get("chapter_id")
                text = book.get(cid, "")
                marker = f"==== Блок {cid} ====\n"
                if not text or marker not in body:
                    continue
                section = body.partition(marker)[2]
                # Never recover a tail hidden behind the original token limit.
                prefix = section.split("\n[... текст обрезан ...]", 1)[0]
                if section.startswith(text):
                    fetched[cid] = len(text)
                elif prefix and text.startswith(prefix):
                    fetched[cid] = len(prefix)
            continue
        if name == "semantic_search":
            rows = obs.get("source_fragments") or []
        elif name not in {"fulltext_keyword_search", "async_chapter_analysis"}:
            continue
        for row in rows:
            cid = row.get("chapter_id")
            text = book.get(cid, "")
            a, b = row.get("start"), row.get("end")
            if (row.get("field") == "text" and type(a) is int and type(b) is int
                    and 0 <= a < b <= len(text) and text[a:b] == row.get("snippet")):
                found[cid].append((a, b))
            else:
                trace.append(dict(chapter_id=cid, start=a, end=b,
                                  reason="not a verified book text span"))
    return found, fetched


def scene_context(
    question: str, context: list[Row], observations: list[Row], chapters: list[Row],
    *, radius: int = 1800, max_chars: int = 100_000,
) -> tuple[list[Row], list[Row]]:
    """One budget for prose, excluding labels and unchanged graph cards.

    Expand inside already read blocks. For fragments outside those blocks
    use only their exact text. Do not query another index or another edition.
    """
    if radius < 0 or max_chars <= 0:
        raise ValueError("Invalid scene bounds")
    book = {c["chapter_id"]: c["text"] for c in chapters}
    trace: list[Row] = []
    hits, fetched = _collect(observations, book, trace)
    if not hits:
        return context, trace + [{"reason": "no verified offsets, kept original"}]
    terms = {_stem(t) for t in query_words(question)}
    candidates = []
    for cid in dict.fromkeys([*fetched, *hits]):
        text = book[cid]
        limit = fetched.get(cid, 0)
        windows = [
            _expand(text[:limit], a, b, radius) if b <= limit else (a, b)
            for a, b in hits.get(cid, [])
        ]
        if limit and not windows:
            # A graph-only lead can point anywhere inside the retrieved text.
            windows.append((0, limit))
        for a, b in _merge(windows):
            matched = terms.intersection(_stem(t) for t in query_words(text[a:b]))
            count = sum(a <= x and y <= b for x, y in hits.get(cid, []))
            candidates.append((cid, a, b, matched, count))
    remaining = max_chars
    covered: set[str] = set()
    seen: set[int] = set()
    passages = []
    while candidates:
        def priority(item: tuple[int, int, int, set[str], int]) -> tuple[int, ...]:
            cid, _, _, words, count = item
            return (len(words - covered), int(cid not in seen),
                    len(words), int(cid in fetched), count)

        best = max(candidates, key=priority)
        candidates.remove(best)
        cid, a, b, words, count = best
        meta = dict(chapter_id=cid, start=a, end=b, field="text",
                    matches=sorted(words), hits=count)
        if b - a > remaining:
            trace.append(dict(meta, reason="scene exceeds remaining budget"))
            continue
        text = book[cid]
        partial = a > 0 or b < len(text)
        mark = "фрагмент" if partial else "полный текст"
        passages.append(f"Блок {cid} · {mark} [{a}, {b})\n{text[a:b]}")
        trace.append(dict(meta, reason="included", clipped=partial))
        remaining -= b - a
        seen.add(cid)
        covered.update(words)
    if not passages:
        return context, trace + [{"reason": "no scene fits, kept original"}]
    packed = [{"book_scenes": "\n\n".join(passages)}]
    for block in context:
        for tool, value in block.items():
            if tool in _GRAPH:
                hints = value.partition(f"[{tool}:chapters_text]")[0].strip()
                if hints:
                    packed.append({tool: hints})
    return packed, trace
