"""H5 paired retrieval. Run from scenatio_helper with PYTHONPATH=."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from collect import book, embedding, old_vectors
from opensearchpy import OpenSearch
from profiles import ROOT, chat, dump, read, sha, vectorize

from src.agent.services.search_experiment import Row
from src.agent.services.search_gap import PLAN_SYSTEM, parse_plan, second_round

INDEX = "mvp01"
CLIENT = OpenSearch(
    hosts=["127.0.0.1:19235"],
    timeout=20,
    max_retries=0,
    retry_on_timeout=False,
)


def search(query: str, k: int) -> Row:
    # The ensemble fixes k at 20 even when its caller requests more results.
    vector = embedding(None, query)
    if len(vector) != 1536:
        raise ValueError("embedding size")
    return CLIENT.search(
        index=INDEX,
        body={
            "size": k,
            "_source": ["text", "metadata"],
            "query": {
                "knn": {
                    "vector_field": {
                        "vector": vector,
                        "k": k,
                        "filter": {"term": {"metadata.source.keyword": "book"}},
                    }
                }
            },
        },
    )


def run(item: Row, variant: str) -> None:
    n, question = item["id"], item["question"]
    msg = read(ROOT / "messages" / variant / f"{n}.json")
    selected = read(ROOT / "selection" / variant / f"{n}.json")
    base = read(ROOT / "retrieval/B0" / f"{n}.json")
    assert question == selected["question"] == base["question"]
    assert msg["id"] == n and selected["user_hash"] == sha(msg["user"])
    occupied = list(map(tuple, selected["intervals"]))
    source = dict(
        id=n,
        question=question,
        variant=variant,
        index=INDEX,
        user_hash=selected["user_hash"],
        intervals=occupied,
        first_search=base["observations"][0]["input"],
    )
    series = "plan_" + variant
    for mode in ("deep", "gap"):
        path = ROOT / "second" / f"{variant}_{mode}" / f"{n}.json"
        if path.exists():
            saved = read(path)
            assert saved["user_hash"] == source["user_hash"]
            continue
        start = perf_counter()
        plan = dict(query=question, stop="", strategy="original_deeper")
        problem = ""
        if mode == "gap":
            prompt = dict(id=n, system=PLAN_SYSTEM, user=msg["user"])
            try:
                raw = chat(series, prompt)
                plan = parse_plan(raw, question)
            except Exception as exc:
                problem = type(exc).__name__
                plan = dict(query="", stop="planner_error")
            plan.update(call=f"calls/{series}/{n}", system_hash=sha(PLAN_SYSTEM))
        query = plan["query"]
        stop = plan["stop"]
        if not stop and query not in old_vectors:
            try:
                vectorize([query])
            except Exception as exc:
                problem = type(exc).__name__
                stop = "embedding_error"
        out = second_round(query, book, occupied, search, stop=stop)
        if problem:
            out["error"] = problem
        out.update(
            source,
            mode=mode,
            plan=plan,
            seconds=perf_counter() - start,
            embedding_hash=sha(query) if query and not stop else None,
        )
        dump(path, out)
        print(variant, mode, n, out["chars"], out["stop"], out["error"], flush=True)


def main(split: str, variants: list[str]) -> None:
    items = read(ROOT / "inputs" / f"{split}.json")
    assert all(set(i) == {"id", "question"} for i in items)
    assert CLIENT.info()["cluster_name"] == "generator-p0-01"
    with ThreadPoolExecutor(10) as pool:
        for variant in dict.fromkeys(variants):
            tasks = [pool.submit(run, item, variant) for item in items]
            for task in tasks:
                task.result()


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("second.py SPLIT VARIANT [VARIANT ...]")
    main(sys.argv[1], sys.argv[2:])
