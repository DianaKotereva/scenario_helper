"""Generate all six final messages without loading any gold."""

from dataclasses import asdict
from pathlib import Path
import sys
from collect import book, _append_context_from_tool, answer_agent
from planning import summaries
from profiles import ROOT as PREV, dump, read, sha
from src.agent.services.expanded_reading import ReadingPolicy, expanded_reading
from src.agent.services.search_experiment import size

ROOT = Path(__file__).resolve().parent
POLICIES = dict(
    B0=ReadingPolicy("initial", graph_extra=3),
    Graph10=ReadingPolicy("initial", graph_extra=10),
    Mix20=ReadingPolicy("mixed", 20),
    Scene20=ReadingPolicy("episode", 20),
    Both30=ReadingPolicy("episode", 20, 10),
    Window30=ReadingPolicy("episode", 20, 10, 18000),
)


def make(n: str) -> None:
    ref = read(PREV / "retrieval/B0" / f"{n}.json")
    msg = read(PREV / "messages/B0" / f"{n}.json")
    q = ref["question"]
    obs = ref["observations"]
    hits = []
    for f in ref["ui"]:
        if f["field"] == "text":
            c, a, b = f["chapter_id"], f["start"], f["end"]
            assert book[c][a:b] == f["snippet"] and f["snippet"].strip() in msg["user"]
            hits.append((c, a, b))
    for v, policy in POLICIES.items():
        data = expanded_reading(q, obs, book, summaries, hits, policy)
        ctx = {}
        for i in obs[:6]:
            _append_context_from_tool(ctx, i["tool_name"], i["context"])
        chosen = data["full"][len(data["first"]) :]
        if chosen:
            body = "\n\n".join(f"==== Блок {c} ====\n{book[c]}" for c in chosen)
            _append_context_from_tool(ctx, "chapter_fetch", dict(chapters_text=body))
        if data["extra"]:
            body = "\n\n".join(
                f"Блок {c} · текст [{a}, {b})\n{book[c][a:b]}"
                for c, a, b in data["extra"]
            )
            _append_context_from_tool(ctx, "chapter_fetch", dict(chapters_text=body))
        user = answer_agent.make_user_prompt(
            user_question=q, thoughts=[], context=ctx["context"]
        )["messages"][0][1]
        if v == "B0":
            assert msg["user"] == user, (n, chosen, ref["fetch"])
        assert all(book[c] in user for c in data["full"])
        assert all(book[c][a:b].strip() in user for c, a, b in data["extra"])
        data.update(
            policy=asdict(policy),
            chars=size(data["intervals"]),
            hash=sha(user),
            length=len(user),
        )
        dump(ROOT / "selection" / v / f"{n}.json", data)
        dump(
            ROOT / "messages" / v / f"{n}.json",
            dict(id=n, system=msg["system"], user=user),
        )
    print(n, flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        items = read(PREV / "inputs" / f"{s}.json")
        assert all(set(j) == {"id", "question"} for j in items)
        dump(ROOT / "inputs" / f"{s}.json", items)
        for j in items:
            make(j["id"])
