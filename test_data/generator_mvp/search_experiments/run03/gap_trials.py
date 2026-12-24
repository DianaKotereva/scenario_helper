"""One planner call per unique scene input with matched deeper-search controls."""

from __future__ import annotations

import json
from threading import Lock

import httpx
import numpy as np
from assemble import book, inputs, render
from combo_io import KEYS, LEDGER, ROOT, ask, batch, cases, dump, read
from profiles import sha
from second import CLIENT, INDEX, embedding

from src.agent.services.search_gap import PLAN_SYSTEM, parse_plan, second_round

LOCK = Lock()
VECTORS = ROOT / "vectors"
VECTORS.mkdir(exist_ok=True)


def vector(text: str) -> list[float]:
    with LOCK:
        key = sha(text)
        path = VECTORS / f"{key}.json"
        if not path.exists():
            body = {"input": [text], "model": "text-embedding-3-small"}
            reserve = (len(text.encode("utf-8")) + 16) * 5.16 / 20e6
            assert reserve + sum(read(p)["reserve"] for p in VECTORS.glob("*.json")) < 1
            base = KEYS["OPENAI_API_BASE"].rstrip("/")
            assert base == "https://api.proxyapi.ru/openai/v1"
            record = {"reserve": reserve, "request": body}
            dump(path, record)
            response = httpx.post(
                base + "/embeddings",
                json=body,
                timeout=60,
                headers={"Authorization": "Bearer " + KEYS["OPENAI_API_KEY"]},
            )
            response.raise_for_status()
            path.with_suffix(".raw").write_bytes(response.content)
            dump(path, dict(record, usage=response.json()["usage"]))
        data = json.loads(path.with_suffix(".raw").read_bytes())
        vec = data["data"][0]["embedding"]
        assert len(vec) == 1536 and np.isfinite(vec).all()
        return vec


def search(vec: list[float], k: int) -> dict:
    knn = {
        "vector": vec,
        "k": k,
        "filter": {"term": {"metadata.source.keyword": "book"}},
    }
    return CLIENT.search(
        index=INDEX,
        body={
            "size": k,
            "_source": ["text", "metadata"],
            "query": {"knn": {"vector_field": knn}},
        },
    )


def run(n: str) -> None:
    if all(
        (ROOT / "selection" / v / f"{n}.json").exists()
        for v in ("Gap", "IdentityGap", "Deeper", "IdentityDeeper")
    ):
        return
    q, obs, hits = inputs(n)
    seen = {}
    for parent, guided, control in [
        ("Scene20", "Gap", "Deeper"),
        ("Identity", "IdentityGap", "IdentityDeeper"),
    ]:
        msg = read(ROOT / "messages" / parent / f"{n}.json")
        base = read(ROOT / "selection" / parent / f"{n}.json")
        assert sha(msg["user"]) == base["hash"]
        if base["hash"] not in seen:
            raw = ask("plan" + parent, dict(msg, system=PLAN_SYSTEM))
            try:
                plan = parse_plan(raw, q)
            except (TypeError, KeyError, ValueError):
                plan = {"query": "", "stop": "invalid_plan"}
            seen[base["hash"]] = (parent, plan)
        source, plan = seen[base["hash"]]
        context = obs[:6]
        if parent == "Identity":
            from collect import retrieve_agent, snapshot_data

            from src.agent.services.graph_cards import graph_context

            data = read(ROOT / "identity" / f"{n}.json")
            context = obs[:4] + [
                dict(
                    obs[4],
                    context=graph_context(
                        q,
                        data["entities"],
                        snapshot_data,
                        hints=obs[4]["input"]["hints"],
                    ),
                ),
                dict(
                    obs[5],
                    context=retrieve_agent._format_phase_b_context(
                        data["graph"], q, data["trace"]["graph_hints"]
                    ),
                    selected_items=data["graph"],
                ),
            ]
        for v in (guided, control):
            info = plan if v == guided else {"query": q, "stop": ""}
            result = second_round(
                info["query"],
                book,
                list(map(tuple, base["intervals"])),
                lambda t, k, is_guided=(v == guided): search(
                    vector(t) if is_guided else embedding(None, t), k
                ),
                stop=info["stop"],
            )
            assert not result["error"], (n, v, result["error"])
            render(
                n,
                v,
                q,
                context,
                hits,
                {
                    "full": base["full"],
                    "extra": result["extra"],
                    "trace": result["trace"],
                    "plan": info,
                    "planner": source if v == guided else None,
                    "stop": result["stop"],
                    "added_chars": result["chars"],
                },
            )
            item = read(ROOT / "selection" / v / f"{n}.json")
            if not result["extra"]:
                assert item["hash"] == base["hash"]


if __name__ == "__main__":
    assert CLIENT.info()["cluster_name"] == "generator-p0-01"
    batch(run, cases(), workers=10)
    print(LEDGER.totals())
