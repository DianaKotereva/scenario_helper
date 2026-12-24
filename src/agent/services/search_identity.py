"""H4 replay. Both graph traversals use the supplied snapshot, never a global book."""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from copy import deepcopy
from functools import lru_cache
from typing import Any

from src.agent.services.text_search import _stem, query_words

Row = dict[str, Any]
Snapshot = dict[str, list[Row]]
_EDGE = (
    "relation_id", "source_entity", "target_entity", "source_entity_id",
    "target_entity_id", "description", "type", "chapter_id", "source_id",
)
# These are weak role descriptions even if a legacy alias list promotes them.
_DESCRIPTIONS = set(
    "он она они его её ее ему друг отец мать брат сестра сын дочь мальчик девочка "
    "ребенок ребёнок мужчина женщина юноша девушка старик старуха".split()
)


def _key(row: Row, field: str) -> str:
    if row.get(field):
        return str(row[field])
    raw = json.dumps(row, ensure_ascii=False, sort_keys=True)
    return "local:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def _literal(text: str) -> set[str]:
    """The legacy traversal tokenization, including question words."""
    return set(re.findall(r"[a-zA-Zа-яА-ЯёЁ0-9]{3,}", text.lower()))


@lru_cache(maxsize=8192)
def _words(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[^\W_]+", text.casefold().replace("ё", "е")))


@lru_cache(maxsize=32768)
def _root(word: str) -> str:
    return _stem(word.replace("э", "е"))


_SKIP = set(
    "вас вам ваш нас наш меня мой мне тебя тебе твой себя себе них нам этот него "
    "них нём дай дайте расскажите назови назовите пожалуйста между среди".split()
)
_TIME = set("до после ранее позже утром вечером ночью сначала потом тогда перед теперь".split())


@lru_cache(maxsize=32768)
def _match(form: str, words: tuple[str, ...], confirmed: bool, primary: bool) -> tuple[int, str, str]:
    parts = _words(form)
    if not parts:
        return 0, "", ""
    matches = []
    weak = len(parts) == 1 and parts[0] in _DESCRIPTIONS
    for start in range(len(words) - len(parts) + 1):
        window = words[start:start + len(parts)]
        if not any(w not in _SKIP and w in query_words(w) for w in window):
            continue
        if parts == window:
            level, kind = (6, "full_name") if primary else (
                (5, "confirmed_alias") if confirmed else (3, "unverified_alias")
            )
        elif all(_root(a) == _root(b) for a, b in zip(parts, window)):
            level, kind = (4, "inflection") if primary or confirmed else (2, "alias_form")
        elif (primary and len(parts) == 1 and len(parts[0]) >= 7
              and len(parts[0]) == len(window[0])
              and sum(a != b for a, b in zip(parts[0], window[0])) == 1):
            level, kind = 2, "possible_spelling"
        else:
            continue
        if weak or (not primary and not confirmed and form.islower()):
            level, kind = 1, "description"
        matches.append((level, kind, " ".join(window)))
    return max(matches, default=(0, "", ""))


def _names(question: str, snap: Snapshot, limit: int) -> tuple[list[Row], list[Row]]:
    words = _words(question)
    merged = {r["entity_id"]: r for r in snap["entities_merged"] if r.get("entity_id")}
    ranked = []
    for row in snap["entity_chapter_index"]:
        entity = merged.get(row.get("entity_id"), {})
        primary = row.get("main_name") or entity.get("main_name") or ""
        confirmed = set(row.get("confirmed_aliases") or []) | set(entity.get("confirmed_aliases") or [])
        aliases = set(row.get("aliases") or []) | set(entity.get("alt_names") or []) | confirmed
        forms = [primary, *sorted(aliases)]
        level, kind, mention, matched = max(
            (*_match(form, words, form in confirmed, i == 0), form)
            for i, form in enumerate(forms)
        )
        if level == 0:
            continue
        ref = _key(row, "entity_id")
        chapters = row.get("chapters") or row.get("chapter_ids") or []
        if not row.get("entity_id") and not chapters:
            continue
        score = 10 * level + min(9, len(mention.split()))
        doc = dict(
            entity_id=row.get("entity_id"), main_name=primary,
            aliases=row.get("aliases") or [], chapters=chapters,
            profile_summary=row.get("profile_summary") or "",
            mentions_count=row.get("mentions_count", 0), score=score,
        )
        if not doc["entity_id"]:
            doc.update(local_ref=ref, summary=row.get("summary"),
                       actions_by_chapter=row.get("actions_by_chapter") or [])
        info = dict(ref=ref, kind=kind, mention=mention, form=matched, score=score)
        ranked.append((doc, info))
    # One representative per query mention before filling remaining slots
    # with alternatives (including distinct IDs sharing the same display name).
    ranked.sort(key=lambda x: (-x[0]["score"], -x[0]["mentions_count"], x[1]["ref"]))
    seen: set[str] = set()
    for _, info in ranked:
        info["alternative"] = info["mention"] in seen
        seen.add(info["mention"])
    ranked.sort(key=lambda x: x[1]["alternative"])
    for i, (_, info) in enumerate(ranked, 1):
        info.update(rank=i, selected=i <= limit)
    return [doc for doc, _ in ranked[:limit]], [info for _, info in ranked]


def _expand(
    question: str, snap: Snapshot, hints: Row, limit: int, stable: bool,
) -> list[Row]:
    """Rebuild P0's second entity list after changing first-stage hints."""
    words = _literal(question)
    hinted = set(hints.get("entity_ids") or [])
    tokens = set(hints.get("entity_name_tokens") or [])
    results = []
    for row in snap["entities_merged"]:
        eid = row.get("entity_id")
        fields = [row["main_name"], *(row.get("alt_names") or [])]
        fields.extend(a.get("summary", "") for a in row.get("actions_by_chapter") or [])
        if not eid:
            fields.append(row.get("profile_summary") or row.get("summary") or "")
        overlap = words & _literal(" ".join(fields))
        score = len(overlap) + 2.5 * (bool(eid) and eid in hinted) + 1.5 * bool(overlap & tokens)
        if score:
            result = dict(entity_id=eid, main_name=row["main_name"], score=score,
                          chapters=row.get("chapter_ids") or [], alt_names=row.get("alt_names") or [])
            if not eid:
                result.update(local_ref=_key(row, "entity_id"), summary=row.get("summary"),
                              profile_summary=row.get("profile_summary"),
                              actions_by_chapter=row.get("actions_by_chapter") or [])
            results.append(result)
    results.sort(key=lambda x: (-x["score"], _key(x, "entity_id") if stable else ""))
    return results[:limit]


def _pool(question: str, snap: Snapshot, expanded: list[Row], hints: Row) -> list[Row]:
    """Union before P0's separate overlap and traversal cuts."""
    tokens = _literal(question)
    matched = {e["main_name"].lower() for e in expanded if e.get("entity_id")}
    seeds = {s.lower() for s in hints.get("entity_names") or []} or matched
    pool = []
    for row in snap["relations_merged"]:
        ends = {row[f"{side}_entity"].lower() for side in ("source", "target")}
        text = " ".join([*ends, str(row.get("type", "")), str(row.get("description", ""))])
        score = len(tokens & _literal(text)) + 2.0 * bool(ends & matched)
        if score or ends & seeds:
            pool.append(dict(row=row, score=score, traversal=bool(ends & seeds)))
    return pool


def _old_edges(pool: list[Row], limit: int) -> tuple[list[Row], int]:
    ordered = sorted((x for x in pool if x["score"]), key=lambda x: -x["score"])
    selected = ordered[:limit]
    ids = {x["row"].get("relation_id") for x in selected}
    traversal = [x for x in pool if x["traversal"]][:limit]
    return selected + [
        x for x in traversal if not x["row"].get("relation_id") or x["row"]["relation_id"] not in ids
    ], len(selected)


def _rerank(question: str, entities: list[Row], pool: list[Row]) -> list[Row]:
    """Rank evidence, never turn a lexical match into a new identity or directed edge."""
    words = _words(question)
    terms = {_root(w) for w in query_words(question) if w not in _SKIP}
    temporal = {_root(w) for w in words if w in _TIME or w.isdecimal()}
    order = [_root(w) for w in words]
    mentions: dict[str, set[str]] = defaultdict(set)
    by_id: dict[str, set[str]] = {}
    # A dubious alias on a different node must not outweigh a direct name.
    candidates = []
    strongest: dict[str, int] = defaultdict(int)
    for item in entities:
        if not item.get("entity_id"):
            continue
        name = item["main_name"]
        for form in [name, *(item.get("aliases") or [])]:
            strength, _, span = _match(form, words, False, form == name)
            if strength < 2:
                continue
            for token in _words(span):
                term = _root(token)
                if term in terms:
                    strongest[term] = max(strongest[term], strength)
                    candidates.append((item, term, strength))
    for item, term, strength in candidates:
        if strength == strongest[term]:
            mentions[item["main_name"].casefold()].add(term)
            by_id.setdefault(item["entity_id"], set()).add(term)
    people = set().union(*mentions.values())
    event = terms - people - temporal
    for item in pool:
        row = item["row"]
        desc = [_root(w) for w in _words(row.get("description") or "")]
        ends = []
        conflict = False
        for side in ("source", "target"):
            name = row[f"{side}_entity"].casefold()
            eid = row.get(f"{side}_entity_id")
            if eid and mentions.get(name) and not by_id.get(eid):
                conflict = True
            ends.append(by_id.get(eid, set()) if eid else mentions.get(name, set()))
        direct = ends[0] | ends[1]
        in_text = people.intersection(desc)
        event_hits = event.intersection(desc + [_root(w) for w in _words(row.get("type") or "")])
        pair = bool(ends[0] - ends[1] and ends[1] - ends[0])
        time_hits = temporal.intersection(desc)
        # A verb-like query term between two names is a soft direction cue.
        directed = False
        if pair:
            left, right = (min(order.index(v) for v in group) for group in ends)
            directed = any(v in event_hits for v in order[left+1:right])
        reverse = pair and all(e & in_text for e in ends) and (
            min(desc.index(v) for v in ends[0] & in_text)
            > min(desc.index(v) for v in ends[1] & in_text)
        )
        flags = ("conflict", "hard_conflict_flags", "conflict_flags", "direction_conflict")
        conflict |= any(r.get(k) for k in flags for r in (row, row.get("metadata") or {}))
        # Word order only triggers checking. It never asserts actor or recipient.
        score = (4 * len(event_hits) + 3 * len(direct | in_text)
                 + 5 * pair + len(in_text) + int(bool(conflict or reverse))
                 + 2 * len(time_hits) + int(directed))
        item["reason"] = dict(
            pair=pair, description=sorted(in_text), indirect=sorted(in_text - direct),
            event=sorted(event_hits), time=sorted(time_hits), direction_hint=directed,
            reverse_order=bool(reverse),
            check_source=bool(conflict or reverse),
        )
        item["new_score"] = score
    return sorted(pool, key=lambda x: (
        -x["new_score"], -x["score"], _key(x["row"], "relation_id")
    ))


def identity_search(
    question: str, snapshot: Snapshot, *, names: bool, relations: bool, original: list[Row],
) -> Row:
    """Change either graph stage independently, using no answers or gold fields."""
    first, second = original
    params = first.get("input") or {}
    options = second.get("input") or {}
    limits = options.get("limits") or {}
    if names:
        primary, ranked = _names(question, snapshot, params.get("top_k", 10))
        hints = deepcopy(params.get("hints") or {})
        for key, values in (
            ("chapter_ids", [c for e in primary for c in e["chapters"]]),
            ("entity_ids", [e["entity_id"] for e in primary if e.get("entity_id")]),
            ("entity_names", [e["main_name"] for e in primary if e.get("entity_id")]),
        ):
            hints[key] = sorted(set(hints.get(key) or []) | set(values))
    else:
        primary = deepcopy(first["selected_items"])
        ranked = [dict(rank=i, ref=_key(e, "entity_id"), selected=True, kind="original")
                  for i, e in enumerate(primary, 1)]
        hints = deepcopy(options.get("hints") or {})
    expanded = _expand(question, snapshot, hints, limits.get("max_entities", 10), names)
    pool = _pool(question, snapshot, expanded, hints)
    selected, direct_count = _old_edges(pool, limits.get("max_relations", 20))
    old_rank = {id(x): rank for rank, x in enumerate(selected, 1)}
    if relations:
        ordered = _rerank(question, primary, pool)
        selected = ordered[:len(selected)]
    else:
        ordered = selected + [x for x in pool if id(x) not in old_rank]
    edges = []
    blocks = set(hints.get("chapter_ids") or [])
    blocks.update(c for row in expanded for c in row["chapters"])
    for i, item in enumerate(selected):
        edge = {k: item["row"].get(k) for k in _EDGE}
        if i < direct_count or relations:
            edge["score"] = item.get("new_score", item["score"])
            if edge.get("chapter_id") is None:
                edge["chapter_id"] = edge.get("source_id")
        if i < direct_count and isinstance(edge["chapter_id"], int):
            blocks.add(edge["chapter_id"])
        edges.append(edge)
    source = {r["chapter_id"]: r for r in snapshot["chapters"]}
    chapters = [
        dict(chapter_id=i, source_id=i, title=source[i].get("title", ""),
             snippet=source[i]["text"][:600])
        for i in sorted(blocks.intersection(source))[:limits.get("max_chapters", 5)]
    ]
    trace = dict(
        graph_hints=hints, names=ranked,
        relations=[dict(
            ref=_key(x["row"], "relation_id"), old_rank=old_rank.get(id(x)),
            rank=i, selected=i <= len(edges), original_score=x["score"],
            traversal=x["traversal"], score=x.get("new_score", x["score"]),
            reason=x.get("reason", "legacy"),
        ) for i, x in enumerate(ordered, 1)],
    )
    return dict(entities=primary, graph=dict(entities=expanded, relations=edges,
                                           chapters=chapters), trace=trace)
