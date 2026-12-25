"""Capture actual P0 retrieval independently from the answer and grades."""

from __future__ import annotations

import logging
import os
import sys
from typing import Any
from unittest.mock import patch

import numpy as np
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from profiles import OLD, P0, ROOT, SNAP, dump, read, sha, vectorize

logging.disable(logging.WARNING)
os.environ.update(
    ES_URL="http://127.0.0.1:19235",
    CHAPTERS_INDEX_NAME="mvp01chapters",
    ES_INDEX_NAME="mvp01",
    ES_MAX_RETRIES="0",
    ES_TIMEOUT="20",
    LLM_TYPE="deepseek",
    FORCE_RELOAD="False",
    USE_FAISS="False",
    ES_PICKLE_DOCUMENTS_PATH=str(ROOT / "absent.pkl"),
    GRAPH_PICKLE_PATH=str(ROOT / "absent_graph.pkl"),
    LANGSMITH_TRACING="false",
    LANGCHAIN_TRACING_V2="false",
    SNAPSHOT_DIR=str(SNAP),
    OPENAI_API_KEY="offline",
    DEEPSEEK_API_KEY="offline",
    PYTHON_DOTENV_DISABLED="1",
    ES_RETRIEVER_K="20",
    SCENE20_ENABLED="false",  # Historical B0 baseline, before Scene20 expansion.
    OPENAI_API_BASE="http://127.0.0.1:1",
)
old_vectors = dict(
    zip(read(OLD / "queries.json"), np.load(OLD / "queries.npy"), strict=True)
)


def embedding(self: Any, text: str) -> list[float]:
    if text in old_vectors:
        return old_vectors[text].tolist()
    return np.load(
        ROOT / "embeddings" / f"{sha(text)}.npy", allow_pickle=False
    ).tolist()


messages = []


def record(prompt: Any) -> AIMessage:
    messages.append([m.content for m in prompt.to_messages()])
    return AIMessage(content='{"has_evidence":false,"final_answer":"Контроль поиска"}')


mock = RunnableLambda(record)
mock.model_copy = lambda **kwargs: mock
for fixture in (
    patch("dotenv.load_dotenv", return_value=False),
    patch("langchain_deepseek.ChatDeepSeek", return_value=mock),
    patch("langchain_openai.OpenAIEmbeddings.embed_query", embedding),
):
    fixture.start()

from src.agent.agent_graph.agent_graph import app
from src.agent.agent_graph.nodes.agent_nodes import (
    _append_context_from_tool as _append_context_from_tool,
    retrieve_agent as retrieve_agent,
)
from src.agent.prompts.final_answer_prompt import answer_agent as answer_agent
from src.utils.snapshot_source import snapshot

mode, snapshot_data = snapshot()
assert mode == "full"
book = {x["chapter_id"]: x["text"] for x in snapshot_data["chapters"]}


def collect(name: str) -> None:
    items = read(ROOT / "inputs" / f"{name}.json")
    assert all(set(i) == {"id", "question"} for i in items)
    vectorize([i["question"] for i in items if i["question"] not in old_vectors])
    for item in items:
        q = item["question"]
        n = item["id"]
        path = ROOT / "retrieval" / "B0" / f"{n}.json"
        if path.exists():
            assert read(path)["question"] == q
            continue
        messages.clear()
        state = app.invoke({"user_question": q})
        assert (
            not state["failed_tools"]
            and not state["missing_chapter_ids"]
            and len(messages) == 1
        )
        obs = state["observations"]
        if name == "dev":
            ref = read(P0 / "calls/cards2" / n / "request.json")
            assert messages[0] == [m["content"] for m in ref["messages"]], n
        record_data = dict(
            question=q,
            observations=obs,
            ui=state["source_fragments"],
            fetch=state["read_chapter_ids"],
            calls=state["tool_calls"],
            user_hash=sha(messages[0][-1]),
        )
        dump(path, record_data)
        dump(
            ROOT / "messages/B0" / f"{n}.json",
            dict(id=n, system=messages[0][0], user=messages[0][-1]),
        )
        print(n, len(obs), len(state["read_chapter_ids"]), flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        collect(arg)
