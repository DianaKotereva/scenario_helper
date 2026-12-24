"""Replay must not leak gold data or silently overspend its shared budget."""
import json
from pathlib import Path

import httpx
import pytest

from tools.agent_eval.generator_replay import (
    Budget, MODEL, request_body, run_call,
)


def test_replay_rejects_answer_and_unsafe_id() -> None:
    item = dict(id="case", system="rules", user="question and text")
    body = request_body(item)
    assert body["model"] == MODEL and body["thinking"]["type"] == "disabled"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    for field in ("fact", "required", "final_answer", "raw", "notes"):
        with pytest.raises(ValueError):
            request_body({**item, field: "reference"})
    with pytest.raises(ValueError):
        request_body({**item, "id": "../another"})


def test_shared_reserve_survives_restart(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite"
    first = Budget(path, 1)
    first.reserve("first", 2_000_000)
    other = Budget(path, 1)
    with pytest.raises(ValueError):
        other.reserve("other", 2_000_000)
    with pytest.raises(ValueError):
        Budget(path, 2)
    first.settle("first", {"prompt_tokens": 10, "completion_tokens": 5})
    assert other.totals() == {"pending_usd": 0, "spent_upper_usd": 0.000009}
    other.reserve("other", 2_000_000)


def test_raw_before_parsing_and_failure_without_secrets(tmp_path: Path) -> None:
    raw = "  \r\nне JSON"
    budget = Budget(tmp_path / "ledger.sqlite", 1)
    item = dict(id="first", system="rules", user="source")
    response = httpx.Response(200, json={
        "choices": [{"message": {"content": raw}, "finish_reason": "stop"}],
        "model": MODEL, "usage": {"prompt_tokens": 10, "completion_tokens": 1},
    })
    with httpx.Client(transport=httpx.MockTransport(lambda req: response)) as client:
        run_call(item, tmp_path, budget, client)
    assert (tmp_path / "first/raw.txt").read_bytes() == raw.encode("utf-8")
    assert budget.totals()["pending_usd"] == 0
    failure = httpx.Response(403, text="PRIVATE")
    with httpx.Client(transport=httpx.MockTransport(lambda req: failure)) as client:
        run_call({**item, "id": "second"}, tmp_path, budget, client)
    log = (tmp_path / "second/call.json").read_text(encoding="utf-8")
    assert "PRIVATE" not in log and json.loads(log)["http"] == 403
    assert budget.totals()["pending_usd"] > 0
