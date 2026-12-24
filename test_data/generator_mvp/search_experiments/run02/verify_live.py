"""End-to-end retrieval, including real chapter reads, without provider calls."""

from pathlib import Path
import random
from collect import (
    app,
    messages,
    answer_agent,
    _append_context_from_tool,
    retrieve_agent,
    book,
)
from profiles import read, dump, sha
from prepare import POLICIES
from planning import summaries
from src.agent.services.expanded_reading import expanded_reading

ROOT = Path(__file__).resolve().parent


def run(name: str) -> None:
    items = read(ROOT / "inputs" / f"{name}.json")
    random.Random(127).shuffle(items)
    for i in items:
        n, q = i["id"], i["question"]
        messages.clear()
        state = app.invoke({"user_question": q})
        assert not state["failed_tools"] and not state["missing_chapter_ids"]
        ref = read(ROOT / "messages/B0" / f"{n}.json")
        assert messages == [[ref["system"], ref["user"]]], n
        obs = state["observations"]
        hits = [
            (x["chapter_id"], x["start"], x["end"])
            for x in state["source_fragments"]
            if x["field"] == "text"
        ]
        results = {}
        for v, mode in POLICIES.items():
            selected = expanded_reading(q, obs, book, summaries, hits, mode)
            chosen = selected["full"][len(selected["first"]) :]
            ctx = {}
            for row in obs[:6]:
                _append_context_from_tool(ctx, row["tool_name"], row["context"])
            if chosen:
                fresh = retrieve_agent.tool_chapter_fetch(
                    chapter_ids=chosen, max_chapters=len(chosen)
                )
                assert not fresh["failed_ids"] and not fresh["rejected_items"]
                _append_context_from_tool(ctx, "chapter_fetch", fresh["context"])
            if selected["extra"]:
                spans = selected["extra"]
                text = "\n\n".join(
                    f"Блок {c} · текст [{a}, {b})\n{book[c][a:b]}" for c, a, b in spans
                )
                _append_context_from_tool(
                    ctx, "chapter_fetch", dict(chapters_text=text)
                )
            msg = answer_agent.make_user_prompt(
                user_question=q, thoughts=[], context=ctx["context"]
            )["messages"][0][1]
            data = read(ROOT / "selection" / v / f"{n}.json")
            assert sha(msg) == data["hash"] and data["full"] == selected["full"], (n, v)
            results[v] = dict(sha256=sha(msg), added=chosen, matched=True)
        dump(ROOT / "checks/live" / f"{n}.json", results)
        print(n, flush=True)


if __name__ == "__main__":
    for s in ["dev", "known", "val", "test"]:
        run(s)
