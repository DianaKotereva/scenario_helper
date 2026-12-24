import random

from collect import _append_context_from_tool, answer_agent, book, retrieve_agent
from planning import summaries
from profiles import ROOT, dump, read, sha

from src.agent.services.search_experiment import choose, rank_blocks, sources


def verify() -> None:
    output = []
    for split in ["dev", "val", "test"]:
        items = read(ROOT / "inputs" / f"{split}.json")
        random.Random(53).shuffle(items)
        for i in items:
            n = i["id"]
            row = read(ROOT / "retrieval/B0" / f"{n}.json")
            obs = row["observations"]
            assert i["question"] == row["question"] and set(i) == {"id", "question"}
            base = read(ROOT / "selection/B0" / f"{n}.json")
            pool = sources(obs)
            order, _ = rank_blocks(
                i["question"], pool, summaries, method="graph", scene="episode"
            )
            occupied = [
                (f["chapter_id"], f["start"], f["end"])
                for f in row["ui"]
                if f["field"] == "text"
            ]
            occupied += [(c, 0, len(book[c])) for c in pool["initial"]]
            occupied += [
                (j["chapter_id"], 0, len(j["snippet"]))
                for j in obs[5]["selected_items"]["chapters"]
            ]
            picked, _ = choose(order, book, occupied, base["cap"], len(base["chosen"]))
            variant = read(ROOT / "selection/H3" / f"{n}.json")
            assert picked == variant["chosen"] and variant["chars"] <= base["chars"]
            state = {}
            for o in obs[:6]:
                _append_context_from_tool(state, o["tool_name"], o["context"])
            if picked:
                loaded = retrieve_agent.tool_chapter_fetch(
                    chapter_ids=picked, max_chapters=len(picked)
                )
                assert not loaded["failed_ids"]
                _append_context_from_tool(state, "chapter_fetch", loaded["context"])
            final = answer_agent.make_user_prompt(
                user_question=i["question"], thoughts=[], context=state["context"]
            )["messages"][0][1]
            assert sha(final) == variant["user_hash"]
            output.append(dict(id=n, blocks=picked, sha256=sha(final), match=True))
    dump(ROOT / "checks" / "live_h3.json", output)
    print(len(output))


if __name__ == "__main__":
    verify()
