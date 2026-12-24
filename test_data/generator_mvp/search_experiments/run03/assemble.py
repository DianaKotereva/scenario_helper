"""Reconstruct the answer input and independently check every reported interval."""

from __future__ import annotations

import copy
import sys

from collect import (
    _append_context_from_tool,
    answer_agent,
    book,
    retrieve_agent,
    snapshot_data,
)
from combo_io import BASE, HIST, ROOT, cases, dump, read
from planning import summaries
from profiles import sha

from src.agent.services.expanded_reading import ReadingPolicy, expanded_reading
from src.agent.services.graph_cards import graph_context
from src.agent.services.search_experiment import size, sources, union
from src.agent.services.search_identity import identity_search


def inputs(n: str) -> tuple[str, list, list]:
    row = read(HIST / "retrieval/B0" / f"{n}.json")
    hits = [
        (f["chapter_id"], f["start"], f["end"])
        for f in row["ui"]
        if f["field"] == "text"
    ]
    return row["question"], row["observations"], hits


def h4(q: str, obs: list, n: str) -> list:
    data = identity_search(
        q, snapshot_data, names=True, relations=True, original=obs[4:6]
    )
    dump(ROOT / "identity" / f"{n}.json", data)
    changed = copy.deepcopy(obs[:6])
    changed[4].update(
        selected_items=data["entities"],
        context=graph_context(
            q, data["entities"], snapshot_data, hints=obs[4]["input"]["hints"]
        ),
    )
    changed[5].update(
        selected_items=data["graph"],
        context=retrieve_agent._format_phase_b_context(
            data["graph"], q, data["trace"]["graph_hints"]
        ),
    )
    return changed


def render(n: str, v: str, q: str, obs: list, hits: list, data: dict) -> None:
    first = obs[2]["input"]["chapter_ids"]
    full = data["full"]
    assert full[: len(first)] == first and len(full) == len(set(full))
    ctx = {}
    for item in obs:
        _append_context_from_tool(ctx, item["tool_name"], item["context"])
    more = full[len(first) :]
    if more:
        text = "\n\n".join(f"==== Блок {c} ====\n{book[c]}" for c in more)
        _append_context_from_tool(ctx, "chapter_fetch", {"chapters_text": text})
    extra = list(map(tuple, data["extra"]))
    if extra:
        text = "\n\n".join(
            f"Блок {c} · текст [{a}, {b})\n{book[c][a:b]}" for c, a, b in extra
        )
        _append_context_from_tool(ctx, "chapter_fetch", {"chapters_text": text})
    user = answer_agent.make_user_prompt(
        user_question=q, thoughts=[], context=ctx["context"]
    )["messages"][0][1]
    previews = []
    if len(obs) > 4:
        for i in obs[5]["selected_items"]["chapters"]:
            c = i["chapter_id"]
            assert book[c].startswith(i["snippet"])
            previews.append((c, 0, len(i["snippet"])))
    initial = hits + previews + [(c, 0, len(book[c])) for c in full]
    for c, a, b in initial + extra:
        assert 0 <= a <= b <= len(book[c]) and book[c][a:b].strip() in user, (
            n,
            v,
            c,
            a,
            b,
        )
    intervals = union(initial + extra)
    assert size(intervals) == size(initial) + sum(b - a for _, a, b in extra)
    if "intervals" in data:
        assert intervals == list(map(tuple, data["intervals"])), (n, v)
    msg = read(BASE / "messages/Scene20" / f"{n}.json")
    same = user == msg["user"]
    if v == "Scene20":
        assert same and full == read(BASE / "selection/Scene20" / f"{n}.json")["full"]
    data.update(
        intervals=intervals,
        chars=size(intervals),
        same=same,
        hash=sha(user),
        length=len(user),
    )
    dump(ROOT / "selection" / v / f"{n}.json", data)
    dump(ROOT / "messages" / v / f"{n}.json", dict(msg, user=user))


def make(n: str, mode: str) -> None:
    q, obs, hits = inputs(n)
    if mode == "base":
        for v, rows in [("Scene20", obs[:6]), ("Identity", h4(q, obs, n))]:
            data = expanded_reading(
                q, rows, book, summaries, hits, ReadingPolicy("episode", 20)
            )
            render(n, v, q, rows, hits, data)
    elif mode == "rank":
        rank = read(ROOT / "rank" / f"{n}.json")
        first = sources(obs)["initial"]
        render(
            n,
            "Rerank",
            q,
            obs[:6],
            hits,
            {"full": (first + rank["order"])[:20], "extra": [], "trace": rank},
        )
    elif mode in ("graph", "adaptive"):
        if mode == "graph":
            from graph_trials import trials
        else:
            from adaptive import trials
        for v, data in trials(q, obs, book, summaries, hits).items():
            render(n, v, q, obs[: 4 if v == "NoGraph" else 6], hits, data)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    for mode in sys.argv[1:]:
        for n in cases():
            make(n, mode)
            print(mode, n, flush=True)
