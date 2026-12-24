"""Verify live full-block fetches and frozen dev-only retrieval queues."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import tiktoken
from opensearchpy import OpenSearch

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parents[1] / "run01"
sys.path.insert(0, str(PRIOR))
with patch("dotenv.dotenv_values", return_value={}):
    from collect import book
    from profiles import SNAP, read, sha

from src.agent.agent_graph.nodes.agent_nodes import _append_context_from_tool
from src.agent.prompts.retrieve_prompt import retrieve_agent
from src.agent.services.search_experiment import sources
from src.config import settings


def fetch(ids: list[int]) -> dict[str, Any]:
    result = retrieve_agent.tool_chapter_fetch(chapter_ids=ids, max_chapters=len(ids))
    expected = "\n\n".join(f"==== Блок {i} ====\n{book[i]}" for i in ids)
    assert result["tool_name"] == "chapter_fetch"
    assert not result["failed_ids"] and not result["rejected_items"]
    assert [s["chapter_id"] for s in result["selected_items"]] == ids
    body = result["context"]["chapters_text"]
    state: dict[str, Any] = {}
    _append_context_from_tool(state, result["tool_name"], result["context"])
    appended = state["context"][0]["chapter_fetch"]
    header = "[chapter_fetch:chapters_text]\n"
    return dict(
        ids=ids,
        exact=body == expected,
        appended_exact=appended == header + expected,
        marker="[... текст обрезан ...]" in body,
        original_sha256=sha(expected),
        returned_sha256=sha(body),
        expected_chars=len(expected),
        actual_chars=len(body),
    )


def main() -> None:
    client = OpenSearch(hosts=["127.0.0.1:19235"], max_retries=0)
    cluster = client.info()
    assert cluster["cluster_name"] == "generator-p0-01"
    assert settings.CHAPTERS_INDEX_NAME == "mvp01chapters"
    assert settings.ES_URL == "http://127.0.0.1:19235"
    assert client.count(index="mvp01chapters")["count"] == len(book) == 155
    assert client.count(index="mvp01")["count"] == 1802
    enc = tiktoken.get_encoding("cl100k_base")
    singles = [
        dict(**fetch([i]), tokens=len(enc.encode_ordinary(book[i]))) for i in book
    ]
    old = PRIOR.parents[1] / "search_01"
    trace = read(old / "trace.json")
    sim = read(old / "sim.json")["results"]
    cases = {}
    assert len(trace) == 20
    for n, t in trace.items():
        selection = read(PRIOR / "selection/B0" / f"{n}.json")
        base = read(PRIOR / "retrieval/B0" / f"{n}.json")
        pool = selection["pool"]
        g = pool["graph"]
        initial = pool["initial"]
        cases[n] = dict(
            order_exact=t["graph_queue"] == g,
            rebuilt_exact=sources(base["observations"]) == pool,
            graph_size=len(g),
            graph_sha256=sha(json.dumps(g)),
            b0_exact=initial + g[:3] == base["fetch"] == sim[n]["reference"]["blocks"],
            chosen_exact=selection["chosen"] == t["extra"] == g[:3],
            graph10_exact=initial + g[:10] == sim[n]["first_then_graph_10"]["blocks"],
            mixed20_exact=pool["mixed"][:20] == sim[n]["mixed_20"]["blocks"],
            live_b0=fetch(g[:3]),
            live_graph10=fetch(g[:10]),
        )
    checks = singles + [
        v[key] for v in cases.values() for key in ("live_b0", "live_graph10")
    ]
    report = dict(
        endpoint=settings.ES_URL,
        cluster=cluster["cluster_name"],
        version=cluster["version"]["number"],
        chapter_index=settings.CHAPTERS_INDEX_NAME,
        snapshot_sha256=hashlib.sha256(
            (SNAP / "chapters.jsonl").read_bytes()
        ).hexdigest(),
        encoding="cl100k_base",
        token_limit=settings.MAX_CHAPTER_TOKENS,
        largest_tokens=max(s["tokens"] for s in singles),
        total_chars=sum(map(len, book.values())),
        chapter_count=len(book),
        single_exact=sum(x["exact"] for x in singles),
        checked_fetches=len(checks),
        exact=sum(x["exact"] for x in checks),
        appended_exact=sum(x["appended_exact"] for x in checks),
        truncations=sum(x["marker"] for x in checks),
        header="==== Блок {id} ====\n{text}",
        separator="\n\n",
        dev_checks={
            key: sum(v[key] for v in cases.values())
            for key in next(iter(cases.values()))
            if key.endswith("_exact")
        },
        dev_graph_entries=sum(v["graph_size"] for v in cases.values()),
    )
    print(report)
    (HERE / "live.json").write_text(
        json.dumps(
            dict(**report, singles=singles, cases=cases), ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    assert report["exact"] == report["appended_exact"] == len(checks)
    assert not report["truncations"]
    assert all(value == 20 for value in report["dev_checks"].values())


if __name__ == "__main__":
    main()
