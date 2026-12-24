"""Experimental evidence selection over frozen retrieval observations."""
from __future__ import annotations

import re
from collections import Counter
from itertools import zip_longest
from typing import Any, Iterable

from src.agent.services.text_search import _stem, query_words

Row = dict[str, Any]
Span = tuple[int, int, int]


def unique(ids: Iterable[int | None]) -> list[int]:
    return list(dict.fromkeys(i for i in ids if isinstance(i, int)))


def terms(text: str) -> set[str]:
    return {_stem(w) for w in query_words(text)}


def sources(observations: list[Row]) -> dict[str, list[int]]:
    """Keep initial hits, graph-only hints and merged scores distinct."""
    sem, lex, fetch, _, names, graph = observations[:6]
    vector = sem["hints"]["chapter_ids"]
    words = lex["hints"]["chapter_ids"]
    mixed = unique(i for p in zip_longest(words, vector) for i in p)
    first = fetch["input"]["chapter_ids"]
    edges = unique(e.get("chapter_id") for e in graph["selected_items"]["relations"])
    previews = [c["chapter_id"] for c in graph["selected_items"]["chapters"]]
    linked = unique(c for e in names["selected_items"] for c in e["chapters"])
    seen = set(names["input"]["hints"]["chapter_ids"]) | set(first)
    order = unique(edges + previews + sorted(set(linked) - seen))
    return dict(vector=vector, words=words, initial=first, mixed=mixed,
                edges=edges, previews=previews, linked=linked,
                graph=[i for i in order if i not in first])


def union(intervals: Iterable[Span]) -> list[Span]:
    result: list[Span] = []
    for c, a, b in sorted(intervals):
        if b <= a:
            continue
        if result and result[-1][0] == c and a <= result[-1][2]:
            result[-1] = (c, result[-1][1], max(result[-1][2], b))
        else:
            result.append((c, a, b))
    return result


def size(intervals: Iterable[Span]) -> int:
    return sum(b - a for _, a, b in union(intervals))


def rank_blocks(
    question: str, pool: dict[str, list[int]], summaries: dict[int, str],
    *, method: str, scene: str = "", priority: list[int] | None = None,
) -> tuple[list[int], dict[int, Row]]:
    """Rank without access to labels or identifiers of evaluation questions."""
    initial = set(pool["initial"])
    sem, lex = pool["vector"], pool["words"]
    neighbors = [i + j for j in (1, -1) for i in sem + lex]
    ids = unique(sem + lex + pool["graph"] + pool["linked"])
    if scene:
        ids = unique(ids + neighbors)
    ids = [c for c in ids if c in summaries and c not in initial]
    words = terms(question)
    profiles = {c: terms(summaries[c]) for c in set(ids) | initial}
    freq = Counter(w for p in profiles.values() for w in p)
    scores: dict[int, Row] = {}
    seeds = set(sem) & initial
    for cid in ids:
        channels = [pool[k] for k in ("vector", "words", "edges")]
        rec = sum(1 / (61 + seq.index(cid)) for seq in channels if cid in seq)
        near = sum(1 / (1 + abs(cid - i)) for i in sem)
        overlap = words & profiles[cid]
        focus = sum(1 / freq[w] ** 0.5 for w in sorted(overlap))
        # A rare shared term between nearby episodes matters more than a
        # frequent protagonist. Penalise distance across unrelated episodes.
        continuity = max((
            sum(1 / freq[w] for w in sorted(profiles[cid] & profiles[s]))
            / (1 + abs(cid - s)) for s in seeds if abs(cid - s) <= 3
        ), default=0.0)
        scores[cid] = dict(rrf=rec, near=near, shared=continuity, focus=focus,
                           matches=sorted(overlap))
    if method == "mixed":
        order = pool["mixed"]
    elif method == "graph" and not scene:
        order = pool["graph"]
    elif method == "llm":
        allowed = [i for i in priority or [] if i in ids]
        order = unique(allowed + sorted(ids, key=lambda i: -scores[i]["rrf"]))
    else:
        def score(cid: int) -> float:
            s = scores[cid]
            value = 0.0 if method == "graph" else 60 * s["rrf"]
            if method == "content":
                value += 2 * s["focus"]
            if scene == "near":
                value += s["near"]
            elif scene == "episode":
                value += s["shared"] + s["near"] / 2 + s["focus"]
            return value

        order = sorted(ids, key=lambda i: -score(i))
    return [c for c in order if c in ids], scores


def choose(
    order: list[int], book: dict[int, str], occupied: list[Span],
    max_chars: int, slots: int,
) -> tuple[list[int], list[Row]]:
    """Reject oversize blocks without dropping a later candidate that fits."""
    used = list(occupied)
    chosen: list[int] = []
    skipped: list[Row] = []
    for c in unique(order):
        if len(chosen) >= slots:
            break
        if c not in book:
            skipped.append(dict(block=c, reason="unavailable"))
            continue
        trial = used + [(c, 0, len(book[c]))]
        if size(trial) == size(used):
            skipped.append(dict(block=c, reason="already covered"))
        elif size(trial) > max_chars:
            skipped.append(dict(block=c, reason="text limit"))
        else:
            chosen.append(c)
            used = trial
    return chosen, skipped


def extend_windows(
    question: str, book: dict[int, str], windows: list[Span],
    limit: int, mode: str, hints: dict[int, str],
) -> tuple[list[Span], list[Row]]:
    """Propose new text only. No jump outside the matched block."""
    occupied = union(windows)
    proposals: list[tuple[float, Span, str]] = []
    tokens = terms(question)
    for c, a, b in occupied:
        text = book[c]
        if a == 0 and b == len(text):
            continue
        if mode == "fixed":
            proposals.append((0.0, (c, max(0, a-1800), min(len(text), b+1800)), "fixed"))
            continue
        focus = terms(hints.get(c, "")) - tokens
        # Close unfinished dialogue turns before looking elsewhere in the block.
        for point, kind in ((a, "left"), (b, "right")):
            if point <= 0 or point >= len(text):
                continue
            left = text.rfind("\n\n", max(0, point-1000), point)
            right = text.find("\n\n", point, point+1000)
            lo = max(0, point-1000) if left < 0 else left+2
            hi = min(len(text), point+1000) if right < 0 else right
            if left < 0 or lo > point:
                lo = max(0, point-1000)
            cut = text[point-1].isalnum() and text[point].isalnum()
            proposals.append((4.0 + int(cut), (c, lo, hi), kind))
        for match in re.finditer(r"[^\n]+", text):
            i, j = match.span()
            if a <= i and j <= b:
                continue
            words = terms(match[0])
            strength = len(words & tokens) + min(3, len(focus & words)) / 2
            distance = max(a-j, i-b, 0)
            if strength or distance < 1800:
                score = strength + 2 / (1 + distance / 600)
                proposals.append((score, (c, max(0, i-480), min(len(text), j+480)), "passage"))
    extra: list[Span] = []
    trace: list[Row] = []
    remaining = limit
    for score, (c, a, b), kind in sorted(proposals, key=lambda p: -p[0]):
        if remaining <= 0:
            break
        unseen = [(a, b)]
        for cid, start, end in occupied:
            if cid == c:
                unseen = [(x, y) for l, h in unseen
                          for x, y in ((l, min(h, start)), (max(l, end), h)) if x < y]
        add = [(c, x, y) for x, y in unseen]
        length = sum(y-x for _, x, y in add)
        if not length:
            continue
        trace.append(dict(span=(c, a, b), reason=kind, score=score,
                          added=length if length <= remaining else 0))
        if length <= remaining:
            remaining -= length
            extra.extend(add)
            occupied = union(occupied + add)
    return union(extra), trace
