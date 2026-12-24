import copy
import sys
from functools import lru_cache
from typing import Any

from collect import (
    _append_context_from_tool,
    answer_agent,
    book,
    retrieve_agent,
    snapshot_data,
)
from planning import summaries
from profiles import ROOT, dump, read, sha

from src.agent.services.graph_cards import graph_context
from src.agent.services.search_experiment import (
    Row,
    Span,
    choose,
    extend_windows,
    rank_blocks,
    size,
    sources,
    union,
)
from src.agent.services.search_identity import identity_search

EXTRA = 18000
BASES = ["B0", "Mix", "RRF", "Content", "LLM", "Near", "H3", "H4a", "H4b", "H4"]


def spans(ids: list[int]) -> list[Span]:
    return [(i, 0, len(book[i])) for i in ids]


def variant(n: str, specs: list[str]) -> None:
    ref = read(ROOT / "retrieval/B0" / f"{n}.json")
    msg = read(ROOT / "messages/B0" / f"{n}.json")
    q = ref["question"]
    obs = ref["observations"]
    first = obs[2]["input"]["chapter_ids"]
    more = ref["fetch"][len(first) :]
    assert ref["fetch"] == first + more
    hits = [
        (i["chapter_id"], i["start"], i["end"])
        for i in ref["ui"]
        if i["field"] == "text"
    ]
    hits = [(c, a, b) for c, a, b in hits if book[c][a:b].strip() in msg["user"]]

    def initial(rows: list[Row]) -> list[Span]:
        prefixes = []
        for i in rows[5]["selected_items"]["chapters"]:
            c = i["chapter_id"]
            assert book[c].startswith(i["snippet"])
            prefixes.append((c, 0, len(i["snippet"])))
        return union(hits + spans(first) + prefixes)

    cap = size(initial(obs) + spans(more))

    @lru_cache(None)
    def identity(mode: str) -> list[Row]:
        if not mode:
            return obs
        p = ROOT / "cache" / mode / f"{n}.json"
        if not p.exists():
            dump(
                p,
                identity_search(
                    q,
                    snapshot_data,
                    names=mode != "H4b",
                    relations=mode != "H4a",
                    original=obs[4:6],
                ),
            )
        x = read(p)
        out = copy.deepcopy(obs[:6])
        out[4].update(
            selected_items=x["entities"],
            context=graph_context(
                q, x["entities"], snapshot_data, hints=obs[4]["input"]["hints"]
            ),
        )
        out[5].update(
            selected_items=x["graph"],
            context=retrieve_agent._format_phase_b_context(
                x["graph"], q, x["trace"]["graph_hints"]
            ),
        )
        return out

    @lru_cache(None)
    def getrank(mode: str, method: str, scene: str) -> Any:
        pool = sources(identity(mode))
        priority = (
            read(ROOT / "rank" / f"{n}.json")["priority"] if method == "llm" else None
        )
        order, scores = rank_blocks(
            q, pool, summaries, method=method, scene=scene, priority=priority
        )
        return pool, order, scores

    for v in specs:
        path = ROOT / "selection" / v / f"{n}.json"
        if path.exists() and (ROOT / "messages" / v / f"{n}.json").exists():
            continue
        parts = v.split("_")
        mode = next((x for x in parts if x.startswith("H4")), "")
        rows = identity(mode)
        method = next(
            (
                x.lower() if x != "Mix" else "mixed"
                for x in parts
                if x in ("LLM", "RRF", "Content", "Mix")
            ),
            "graph",
        )
        scene = "near" if "Near" in parts else "episode" if "H3" in parts else ""
        pool, order, scores = getrank(mode, method, scene)
        occupied = initial(rows)
        if not mode and method == "graph" and not scene:
            order = more
        window = "fixed" if "Fix" in parts else "target" if "H2" in parts else ""
        strict = "Same" in parts
        ceiling = cap + (EXTRA if window and not strict else 0)
        limit = cap if "Count" not in parts else 10**8
        slots = max(0, len(more) - int(bool(window) and strict))
        selected, skip = choose(order, book, occupied, limit, slots)
        current = union(occupied + spans(selected))
        extra, trace = [], []
        if window:
            hints = {
                c: " ".join(book[c][a:b] for i, a, b in hits if i == c)[:900]
                for c, _, _ in current
            }
            extra, trace = extend_windows(
                q, book, current, min(EXTRA, ceiling - size(current)), window, hints
            )
        if parts[-1] in ("gap", "deep"):
            second = read(ROOT / "second" / v / f"{n}.json")
            extra += list(map(tuple, second["extra"]))
            ceiling += EXTRA
        ctx = {}
        for i in rows[:6]:
            _append_context_from_tool(ctx, i["tool_name"], i["context"])
        if selected:
            body = "\n\n".join(f"==== Блок {c} ====\n{book[c]}" for c in selected)
            _append_context_from_tool(ctx, "chapter_fetch", dict(chapters_text=body))
        if extra:
            body = "\n\n".join(
                f"Блок {c} · текст [{a}, {b})\n{book[c][a:b]}" for c, a, b in extra
            )
            _append_context_from_tool(ctx, "chapter_fetch", dict(chapters_text=body))
        user = answer_agent.make_user_prompt(
            user_question=q, thoughts=[], context=ctx["context"]
        )["messages"][0][1]
        if v == "B0":
            assert msg["user"] == user, (
                n,
                first,
                more,
                selected,
                len(user) - len(msg["user"]),
            )
        combined = union(current + extra)
        if "Count" not in parts:
            assert size(combined) <= ceiling, (n, v)
        dump(
            ROOT / "messages" / v / f"{n}.json",
            dict(id=n, system=msg["system"], user=user),
        )
        dump(
            path,
            dict(
                question=q,
                pool=pool,
                order=order,
                scores=scores,
                chosen=selected,
                skips=skip,
                cap=cap,
                ceiling=ceiling,
                chars=size(combined),
                extra=extra,
                trace=trace,
                intervals=combined,
                user_hash=sha(user),
                ui=ref["ui"],
                left=ceiling - size(combined),
                stop="slot or text limit" if order else "no candidate",
            ),
        )
    print(n, flush=True)


if __name__ == "__main__":
    args = sys.argv[2:] or BASES + ["B0_Fix", "B0_H2", "B0_H2_Same", "B0_Fix_Same"] + [
        v + "_Count" for v in BASES[1:]
    ]
    for s in sys.argv[1].split(","):
        for i in read(ROOT / "inputs" / f"{s}.json"):
            variant(i["id"], args)
