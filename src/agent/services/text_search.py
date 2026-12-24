"""Find literal excerpts with source-local, half-open character offsets."""

import math
import re
from collections import Counter
from typing import Any, Iterable


_WORDS = re.compile(r"[^\W\d_]+")
_FUNCTION_WORDS = frozenset(
    "кто что какой какая какие какое каким каких какую какого который когда где почему "
    "такой такая такие такое образом про для или как над надо нужно теперь только "
    "ответ вопрос глава главы перечисли список все всех расскажи опиши это был была "
    "было были чем себя она они него ему его кому чего кем какова".split()
)
_ENDINGS = (
    "иями", "ями", "ами", "ого", "ему", "ому", "ими", "ыми",
    "ов", "ев", "ей", "ом", "ем", "ам", "ям", "ах", "ях", "ой",
    "ию", "ью", "ия", "ья", "ии", "а", "я", "у", "ю", "е", "и", "ы", "о", "ь",
)


def query_words(query: str) -> list[str]:
    """Keep original inflections. These are search terms, not known aliases."""
    return list(dict.fromkeys(
        word for word in _WORDS.findall(query.lower())
        if len(word) >= 3 and word not in _FUNCTION_WORDS
    ))


def _stem(word: str) -> str:
    for ending in _ENDINGS:
        if len(word) >= len(ending) + 3 and word.endswith(ending):
            return word[:-len(ending)]
    return word


def excerpt(text: str, position: int, limit: int = 600) -> tuple[int, int, str]:
    start = max(0, min(position - limit // 2, len(text) - limit))
    end = min(len(text), start + limit)
    return start, end, text[start:end]


def search_chapters(
    chapters: Iterable[dict[str, Any]], keywords: list[str], max_hits: int
) -> list[dict[str, Any]]:
    """Rank distinct query terms and choose a passage that shows them together."""
    if not keywords or max_hits <= 0:
        return []
    originals = set(keywords)
    stems = {_stem(word) for word in keywords}
    # Match complete words in the original string, preserving Unicode offsets.
    prefixes = "|".join(re.escape(s) for s in sorted(stems))
    pattern = re.compile(rf"\b(?:{prefixes})[^\W\d_]*\b", re.IGNORECASE)
    frequency: Counter[str] = Counter()
    candidates = []
    count = 0
    for chapter in chapters:
        if not isinstance(chapter.get("chapter_id"), int):
            continue
        count += 1
        for field in ("text", "title"):
            source = chapter.get(field) or ""
            hits = []
            for match in pattern.finditer(source):
                word = match.group().lower()
                stem = _stem(word)
                if stem in stems:
                    hits.append((match.start(), match.end(), word, stem))
            if hits:
                frequency.update({stem for _, _, _, stem in hits})
                candidates.append((chapter, field, source, hits))
                break

    weights = {s: 1 + math.log((1 + count) / (1 + df)) for s, df in frequency.items()}
    ranked = []
    for chapter, field, source, hits in candidates:
        # A word repeated many times should not displace a second participant.
        strengths: dict[str, float] = {}
        window: Counter[str] = Counter()
        exact: Counter[str] = Counter()
        left = 0
        best_score = -1.0
        center = 0
        for right, (start, end, word, stem) in enumerate(hits):
            strengths[stem] = max(strengths.get(stem, 0), weights[stem] * (1 + (word in originals)))
            window[stem] += 1
            exact[stem] += word in originals
            while left < right and end - hits[left][0] > 600:
                old = hits[left][3]
                window[old] -= 1
                exact[old] -= hits[left][2] in originals
                if not window[old]:
                    del window[old]
                left += 1
            score = sum(weights[key] * (1 + (exact[key] > 0)) for key in window)
            if score > best_score:
                best_score = score
                center = (hits[left][0] + end) // 2
        start, end, snippet = excerpt(source, center)
        visible = list(dict.fromkeys(
            word for a, b, word, _ in hits if start <= a and b <= end
        ))
        if not visible:
            continue
        ranked.append({
            "chapter_id": chapter["chapter_id"],
            "field": field,
            "start": start,
            "end": end,
            "snippet": snippet,
            "matched_keywords": visible,
            "score": sum(strengths.values()) + best_score,
        })
    ranked.sort(key=lambda hit: (-hit["score"], hit["chapter_id"]))
    return ranked[:max_hits]
