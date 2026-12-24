"""Offline second-pass retrieval. Priority is a search hint, never a proof."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any

from src.agent.services.expanded_reading import ReadingPolicy, expanded_reading
from src.agent.services.search_experiment import Row, Span, size, terms, union
from src.agent.services.search_gap import _novel
from src.agent.services.search_identity import _rerank
from src.agent.services.text_search import _stem, query_words

Goal = tuple[str, ...]
WINDOW = 600  # Same span as the existing lexical search.
LIMIT = 18_000
READS = 3


@lru_cache(maxsize=4096)
def _positions(text: str) -> dict[str, list[int]]:
    """Local inverted index over the book text, keyed only by source text."""
    positions: dict[str, list[int]] = defaultdict(list)
    for match in re.finditer(r"[^\W\d_]{3,}", text):
        word = match[0].lower()
        if query_words(word):
            positions[_stem(word)].append(match.start())
    return dict(positions)


def _events(
    text: str, vocabulary: set[str], start: int, end: int
) -> list[tuple[int, str]]:
    index = _positions(text)
    return sorted(
        (i, w) for w in vocabulary for i in index.get(w, ()) if start <= i < end
    )


def _hits(text: str, goals: set[Goal], start: int, end: int) -> set[Goal]:
    """Look for each term or pair in a single short local context."""
    vocabulary = {w for goal in goals for w in goal}
    events = _events(text, vocabulary, start, end)
    present = {w for _, w in events}
    possible = [g for g in goals if set(g) <= present]
    out = {g for g in possible if len(g) == 1}
    recent: dict[str, int] = {}
    for i, word in events:
        for other, offset in recent.items():
            if i - offset <= WINDOW and other != word:
                pair = tuple(sorted((word, other)))
                if pair in goals:
                    out.add(pair)
        recent[word] = i
    return out


def _graph_goals(question: str, observations: list[Row]) -> dict[Goal, set[int]]:
    """Rerank existing graph hints, without replacing the Scene20 context."""
    goals: dict[Goal, set[int]] = defaultdict(set)
    pool = [
        {"row": edge, "score": edge.get("score") or 0}
        for edge in observations[5]["selected_items"]["relations"]
        if edge.get("source_entity") and edge.get("target_entity")
    ]
    entities = observations[4]["selected_items"]
    for entry in _rerank(question, entities, pool):
        edge, hint = entry["row"], entry["reason"]
        cid = edge.get("chapter_id")
        if not isinstance(cid, int) or not entry["new_score"]:
            continue
        if not (hint["event"] or hint["pair"] or hint["description"]):
            continue
        for a in terms(edge["source_entity"]):
            for b in terms(edge["target_entity"]):
                if a != b:
                    goals[tuple(sorted((a, b)))].add(cid)
    return goals


def _gap(
    question: str,
    book: dict[int, str],
    base: Row,
    linked: dict[Goal, set[int]],
    limit: int = READS,
) -> Row:
    """Greedy cover of new lexical conjunctions and unverified graph hints."""
    text_goals = {g for k in (1, 2) for g in combinations(sorted(terms(question)), k)}
    missing = text_goals | linked.keys()
    for c, a, b in base["intervals"]:
        if not missing:
            break
        # The boundary can cut a word. Avoid looking outside a visible excerpt.
        part = book[c][a:b]
        missing -= _hits(part, missing, 0, len(part))
    trace = [{"unseen": sorted(missing), "graph": bool(linked)}]
    candidates: dict[int, set[Goal]] = {}
    if missing and limit:
        for c, text in book.items():
            if c in base["full"]:
                continue
            targets = {g for g in missing if g in text_goals or c in linked.get(g, ())}
            if targets:
                matches = _hits(text, targets, 0, len(text))
                if matches:
                    candidates[c] = matches
    freq = Counter(g for matches in candidates.values() for g in matches)
    reads: list[int] = []

    def score(cid: int) -> float:
        return sum(
            (len(g) + int(cid in linked.get(g, ()))) / freq[g]
            for g in sorted(candidates[cid] & missing)
        )

    while candidates and missing and len(reads) < limit:
        c = max(candidates, key=lambda i: (score(i), -i))
        matched = candidates[c] & missing
        if not matched:
            break
        trace.append({"block": c, "hits": sorted(matched), "score": score(c)})
        reads.append(c)
        missing -= matched
        del candidates[c]
    trace.append({"stop": "limit" if len(reads) == limit else "no_more_hits"})
    return {
        "full": base["full"] + reads,
        "extra": [],
        "added": reads,
        "trace": trace,
        "intervals": union(base["intervals"] + [(c, 0, len(book[c])) for c in reads]),
    }


def _windows(question: str, book: dict[int, str], base: Row) -> Row:
    """Continue query-bearing excerpts until the next unrelated paragraph."""
    query = terms(question)
    intervals = base["intervals"]
    proposals: list[tuple[float, Span, int]] = []
    for c, a, b in intervals:
        if c in base["full"]:
            continue
        text = book[c]
        focus = terms(text[a:b])
        if not focus & query:
            continue
        for side in (-1, 1):
            offset = a if side < 0 else b
            cursor = offset
            while 0 < cursor < len(text) and abs(cursor - offset) < LIMIT:
                if side < 0:
                    prev = text.rfind("\n", 0, cursor - 1) + 1
                    span = (c, prev, cursor)
                    cursor = prev
                else:
                    boundary = text.find("\n", cursor + 1)
                    end = len(text) if boundary == -1 else boundary
                    span = (c, cursor, end)
                    cursor = end
                part = text[span[1] : span[2]]
                if not part.strip():
                    continue
                words = terms(part)
                shared = len(words & query) + len(words & focus) / max(1, len(words))
                near = max(0, span[1] - b, a - span[2])
                if near and not shared:
                    break
                score = (len(focus & query) + shared) / (1 + near / WINDOW)
                # Propose a contiguous extension. Never jump over an omitted line.
                whole = (c, min(a, cursor), max(b, cursor))
                proposals.append((score, whole, side))
    occupied = intervals
    extra: list[Span] = []
    trace: list[Row] = []
    remaining = LIMIT
    for value, span, side in sorted(proposals, key=lambda x: -x[0]):
        fresh = _novel(span, occupied)
        length = size(fresh)
        if length and length <= remaining:
            trace.append(
                {"span": span, "score": value, "added": length, "direction": side}
            )
            remaining -= length
            extra.extend(fresh)
            occupied = union(occupied + fresh)
    return {
        "full": base["full"][:],
        "intervals": occupied,
        "trace": trace,
        "extra": union(extra),
        "added": [],
    }


def trials(
    question: str,
    observations: list[Row],
    book: dict[int, str],
    summaries: dict[int, str],
    fragments: list[Span],
) -> dict[str, Row]:
    """Keep the original Scene20 prefix and add only source-backed text."""
    base = expanded_reading(
        question,
        observations,
        book,
        summaries,
        fragments,
        ReadingPolicy("episode", 20),
    )
    return {
        "SceneH5": _gap(question, book, base, {}),
        "SceneH4H5": _gap(
            question,
            book,
            base,
            _graph_goals(question, observations),
        ),
        "AdaptiveWindow": _windows(question, book, base),
    }


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def run() -> None:
    root = Path(__file__).resolve().parent
    original = root.parent / "run01"
    ref = root.parent / "run02"
    output = root / "adaptive_checks"
    output.mkdir(exist_ok=True)
    snap = Path("processed_data/final_snapshot_fullbook_verify_20260502")

    def load(file: str, field: str) -> dict[int, str]:
        with (snap / file).open(encoding="utf-8") as src:
            return {i["chapter_id"]: i[field] for i in map(json.loads, src)}

    book = load("chapters.jsonl", "text")
    summaries = load("chapter_summaries.jsonl", "summary")
    cases: set[str] = set()
    for path in sorted((ref / "inputs").glob("*.json")):
        for item in _read(path):
            q, n = item["question"], item["id"]
            assert n not in cases
            cases.add(n)
            initial = _read(original / "retrieval/B0" / f"{n}.json")
            assert initial["question"] == q
            fragments = [
                (i["chapter_id"], i["start"], i["end"])
                for i in initial["ui"]
                if i["field"] == "text"
            ]
            policies = trials(q, initial["observations"], book, summaries, fragments)
            base = _read(ref / "selection/Scene20" / f"{n}.json")
            anchors = list(map(tuple, base["intervals"]))
            base["intervals"] = anchors
            for check in (_gap(q, book, base, {}, limit=0), _gap("", book, base, {})):
                assert check["full"] == base["full"]
                assert check["intervals"] == anchors
            for name, trial in policies.items():
                reads = trial["full"]
                assert reads[: len(base["full"])] == base["full"]
                assert len(set(reads)) == len(reads)
                assert len(trial["added"]) <= READS
                extra = trial["extra"]
                assert size(extra) <= LIMIT
                assert size(extra) == sum(b - a for _, a, b in extra)
                assert not (trial["added"] and extra)
                assert all(0 <= a < b <= len(book[c]) for c, a, b in extra)
                assert size(anchors + extra) == size(anchors) + size(extra)
                cover = union(anchors + extra + [(c, 0, len(book[c])) for c in reads])
                assert trial["intervals"] == cover
                assert not extra or name == "AdaptiveWindow"
                trial["delta_chars"] = size(cover) - size(anchors)
            (output / f"{n}.json").write_text(
                json.dumps(policies, ensure_ascii=False),
                encoding="utf-8",
            )
        print(path.stem, len(cases), flush=True)


if __name__ == "__main__":
    run()
