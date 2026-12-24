"""Compare graph removal, graph boosts and conditional routing on frozen data."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.agent.services.search_experiment import (
    Row,
    Span,
    rank_blocks,
    sources,
    terms,
    union,
    unique,
)


def _graph_signal(
    question: str, observations: list[Row], total_blocks: int
) -> tuple[dict[int, float], set[int]]:
    """Reward direct support for the question. An ambiguous name votes less."""
    query = terms(question)
    if not query:
        return {}, set()
    votes: dict[int, float] = defaultdict(float)
    entities = observations[4]["selected_items"]
    matches = [
        query & terms(" ".join([row["main_name"], *row["aliases"]])) for row in entities
    ]
    ambiguity = Counter(word for match in matches for word in match)
    for row, match in zip(entities, matches, strict=True):
        chapters = set(row["chapters"])
        specificity = 1 - len(chapters) / max(total_blocks, 1)
        weight = sum(1 / ambiguity[w] for w in sorted(match)) / len(query)
        for c in chapters:
            votes[c] += weight * specificity

    corroborated: set[int] = set()
    for edge in observations[5]["selected_items"]["relations"]:
        c = edge.get("chapter_id")
        if not isinstance(c, int):
            continue
        names = terms(f"{edge.get('source_entity')} {edge.get('target_entity')}")
        support = query & (names | terms(edge.get("description") or ""))
        if not support:
            continue
        # A single name repeated in unrelated relations is a weak signal.
        if support & names and len(support) > 1:
            corroborated.add(c)
        votes[c] = max(votes[c], len(support) / len(query))
    return dict(votes), corroborated


def _without_graph(
    question: str, observations: list[Row], summaries: dict[int, str]
) -> list[int]:
    """Use only the first three tools, including the initial full reads."""
    sem, lex, fetch = observations[:3]
    pool = {
        "vector": sem["hints"]["chapter_ids"],
        "words": lex["hints"]["chapter_ids"],
        "initial": fetch["input"]["chapter_ids"],
        "graph": [],
        "linked": [],
        "edges": [],
    }
    order, _ = rank_blocks(question, pool, summaries, method="graph", scene="episode")
    return order


def trials(
    question: str,
    observations: list[Row],
    book: dict[int, str],
    summaries: dict[int, str],
    fragments: list[Span],
) -> dict[str, Row]:
    """Keep initial reads. Disable tool contexts 4 and 5 for NoGraph at replay."""
    pool = sources(observations)
    first = pool["initial"]
    bare = _without_graph(question, observations, summaries)
    scene, scores = rank_blocks(
        question, pool, summaries, method="graph", scene="episode"
    )
    signal, confirmed = _graph_signal(question, observations, len(book))
    base = {
        c: row["shared"] + row["near"] / 2 + row["focus"] for c, row in scores.items()
    }
    # Normalize for questions with different summary lengths and vocabularies.
    # A perfect graph match is worth at most one top scene score.
    scale = max(base.values(), default=0.0) or 1.0
    weighted = {c: base[c] / scale + signal.get(c, 0.0) for c in scene}
    dynamic = sorted(scene, key=lambda c: -weighted[c])
    route = bool(confirmed.intersection(scene))
    previews = []
    for preview in observations[5]["selected_items"]["chapters"]:
        c, text = preview["chapter_id"], preview["snippet"]
        if not book[c].startswith(text):
            raise ValueError("Graph preview and book edition differ")
        previews.append((c, 0, len(text)))

    result: dict[str, Row] = {}
    for name, order in (
        ("NoGraph", bare),
        ("NoGraphRank", bare),
        ("Dynamic", dynamic),
        ("Route", dynamic if route else scene),
    ):
        blocks = unique(first + [c for c in order if c in book])[:20]
        coverage = list(fragments) + [(c, 0, len(book[c])) for c in blocks]
        if name != "NoGraph":
            coverage.extend(previews)
        trace = []
        if name in {"Dynamic", "Route"}:
            for c in blocks[len(first) :]:
                trace.append(
                    {
                        "block": c,
                        "scene": base[c] / scale,
                        "graph": signal.get(c, 0.0),
                        "confirmed": c in confirmed,
                        "using_graph_boost": name == "Dynamic" or route,
                    }
                )
        result[name] = {
            "first": first,
            "full": blocks,
            "selected": blocks,
            "primary_order": order,
            "extra": [],
            "intervals": union(coverage),
            "trace": trace,
        }
    return result


def check() -> None:
    """Audit the offline ablation, independently of labels or model answers."""
    import json

    from src.agent.services.expanded_reading import ReadingPolicy, expanded_reading

    root = Path(__file__).resolve().parent
    destination = root / "graph_checks"
    destination.mkdir(exist_ok=True)
    previous = root.parent / "run01"
    frozen = root.parent / "run02"
    snapshot = (
        root.parents[3] / "processed_data/final_snapshot_fullbook_verify_20260502"
    )

    def read(path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8-sig"))

    def column(file: str, field: str) -> dict[int, str]:
        data = (snapshot / file).read_text(encoding="utf-8").splitlines()
        return {i["chapter_id"]: i[field] for i in map(json.loads, data)}

    book = column("chapters.jsonl", "text")
    summaries = column("chapter_summaries.jsonl", "summary")
    checks: dict[str, Row] = {}
    for split in ("dev", "known", "val", "test"):
        for item in read(frozen / "inputs" / f"{split}.json"):
            n = item["id"]
            x = read(previous / "retrieval/B0" / f"{n}.json")
            q, obs = item["question"], x["observations"]
            assert n not in checks and q == x["question"]
            assert all(i["source"] == "book" for i in obs[0]["selected_items"])
            pool = sources(obs)
            assert pool["initial"] == pool["mixed"][:12]

            def spans(rows: list[Row]) -> list[Span]:
                return [
                    (f["chapter_id"], f["start"], f["end"])
                    for f in rows
                    if f.get("field") == "text"
                ]

            hits = spans(x["ui"])
            assert set(hits) <= set(
                spans(obs[0]["source_fragments"])
                + spans(obs[1]["selected_items"])
                + spans(obs[3]["selected_items"])
            )
            ref = read(frozen / "selection" / "Scene20" / f"{n}.json")
            scene = expanded_reading(
                q, obs, book, summaries, hits, ReadingPolicy("episode", 20)
            )
            assert ref["full"] == scene["full"]
            arms = trials(q, obs, book, summaries, hits)
            masked = obs[:4] + [
                {"input": {"hints": {"chapter_ids": []}}, "selected_items": []},
                {"selected_items": {"chapters": [], "relations": []}},
            ]
            removed = expanded_reading(
                q, masked, book, summaries, hits, ReadingPolicy("episode", 20)
            )
            for key in ("full", "intervals", "primary_order"):
                assert arms["NoGraph"][key] == removed[key]
            assert arms["NoGraph"]["full"] == arms["NoGraphRank"]["full"]
            assert arms["Route"]["full"] in (arms["Dynamic"]["full"], ref["full"])
            for arm in arms.values():
                ids = arm["full"]
                assert ids[: len(pool["initial"])] == pool["initial"]
                assert len(set(ids)) == len(ids) == 20
            bare = arms["NoGraph"]["primary_order"]
            checks[n] = {
                "split": split,
                "semantic_book": len(obs[0]["selected_items"]),
                "text_pool": len(bare) + len(pool["initial"]),
                "only_graph": [
                    c for c in scene["full"] if c not in bare + pool["initial"]
                ],
                "route_dynamic": arms["Route"]["trace"][0]["using_graph_boost"],
                "changed": {
                    k: len(set(v["full"]) - set(scene["full"])) for k, v in arms.items()
                },
                "order_changed": {
                    k: v["full"] != scene["full"] for k, v in arms.items()
                },
                "full": {k: v["full"] for k, v in arms.items()},
            }
    (destination / "checks.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    routed = sum(j["route_dynamic"] for j in checks.values())
    print(len(checks), "checked,", routed, "routed")
    for name in next(iter(checks.values()))["changed"]:
        print(
            name,
            sum(j["order_changed"][name] for j in checks.values()),
            sum(bool(j["changed"][name]) for j in checks.values()),
            sum(j["changed"][name] for j in checks.values()),
        )


if __name__ == "__main__":
    check()
