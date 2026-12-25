"""Scene20 reading policy shared by the live agent and retrieval experiments."""

from __future__ import annotations

from dataclasses import dataclass

from src.agent.services.search_experiment import (
    Row,
    Span,
    extend_windows,
    rank_blocks,
    sources,
    union,
    unique,
)


@dataclass(frozen=True)
class ReadingPolicy:
    channel: str
    primary_target: int = 0
    graph_extra: int = 0
    window_chars: int = 0


SCENE20 = ReadingPolicy("episode", 20)
INITIAL_READS = 12


def scene20_followup(
    question: str, observations: list[Row], snapshot: dict[str, list[Row]],
) -> list[int] | None:
    """Return one additional batch. None requests the legacy graph fallback."""
    summaries = {
        r["chapter_id"]: r["summary"] for r in snapshot.get("chapter_summaries", [])
    }
    if not summaries:
        return None
    by_tool = {r["tool_name"]: r for r in observations}
    required = (
        "semantic_search", "fulltext_keyword_search", "chapter_fetch",
        "async_chapter_analysis", "deterministic_entity_search",
        "deterministic_graph_expand",
    )
    if any(name not in by_tool or by_tool[name].get("error") for name in required):
        return None
    rows = [by_tool[name] for name in required]
    book = {r["chapter_id"]: r["text"] for r in snapshot["chapters"]}
    if not set(rows[2]["input"]["chapter_ids"]) <= summaries.keys():
        return None
    if not isinstance(rows[-1].get("selected_items"), dict):
        return None
    if not isinstance(rows[-2].get("selected_items"), list):
        return None
    selection = expanded_reading(question, rows, book, summaries, [], SCENE20)
    return selection["full"][len(selection["first"]):]


def expanded_reading(
    question: str,
    observations: list[Row],
    book: dict[int, str],
    summaries: dict[int, str],
    fragments: list[Span],
    policy: ReadingPolicy,
) -> Row:
    """Preserve the initial read, including short queues. Never count duplicates."""
    if min(policy.primary_target, policy.graph_extra, policy.window_chars) < 0:
        raise ValueError("Negative evidence budget")
    pool = sources(observations)
    first = pool["initial"]
    graph = pool["graph"]
    if policy.channel == "mixed":
        primary = pool["mixed"]
    elif policy.channel == "episode":
        primary, _ = rank_blocks(
            question, pool, summaries, method="graph", scene="episode"
        )
    elif policy.channel == "initial":
        primary = []
    else:
        raise ValueError("Unknown evidence channel")
    selected = unique(first + [c for c in primary if c in book])
    selected = selected[: max(len(first), policy.primary_target)]
    available = [c for c in graph if c in book and c not in selected]
    added = available[: policy.graph_extra]
    full = selected + added
    previews = []
    for row in observations[5]["selected_items"]["chapters"]:
        c = row["chapter_id"]
        snippet = row["snippet"]
        if not book[c].startswith(snippet):
            raise ValueError("Preview belongs to another edition")
        previews.append((c, 0, len(snippet)))
    covered = union(fragments + previews + [(c, 0, len(book[c])) for c in full])
    extra: list[Span] = []
    trace: list[Row] = []
    if policy.window_chars:
        hints = {
            c: " ".join(book[c][a:b] for i, a, b in fragments if i == c)[:900]
            for c, _, _ in covered
        }
        extra, trace = extend_windows(
            question, book, covered, policy.window_chars, "target", hints
        )
    return dict(
        first=first,
        primary_order=primary,
        selected=selected,
        graph_order=graph,
        graph_overlap=[c for c in graph if c in selected],
        added=added,
        full=full,
        extra=extra,
        intervals=union(covered + extra),
        trace=trace,
    )
