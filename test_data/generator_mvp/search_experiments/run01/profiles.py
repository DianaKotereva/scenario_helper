"""Run-local client. Does not pass label data to either provider."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from dotenv import dotenv_values

from tools.agent_eval.generator_replay import Budget, run_call

ROOT = Path(__file__).resolve().parent
OLD = Path("test_data/mvp_quick_fixes/run01")
P0 = ROOT.parents[1] / "p0_01"
SNAP = Path("processed_data/final_snapshot_fullbook_verify_20260502")
KEYS = dotenv_values(".env")
LOCK = threading.Lock()
BUDGET = Budget(ROOT / "ledger.sqlite", 20)


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path: Path, data: Any) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def vectorize(texts: list[str]) -> None:
    loc = ROOT / "embeddings"
    loc.mkdir(exist_ok=True)
    with LOCK:
        todo = list(
            dict.fromkeys(t for t in texts if not (loc / f"{sha(t)}.npy").exists())
        )
        if not todo:
            return
        cost = sum(len(x.encode("utf-8")) + 10 for x in todo) * 5.16 / 20e6
        assert cost + sum(read(p)["reserve"] for p in loc.glob("batch*.json")) < 1
        data = dict(input=todo, model="text-embedding-3-small")
        path = loc / f"batch{time.time_ns()}.json"
        record = dict(reserve=cost, request=data)
        dump(path, record)
        assert (
            KEYS["OPENAI_API_BASE"].rstrip("/") == "https://api.proxyapi.ru/openai/v1"
        )
        with httpx.Client(timeout=65) as client:
            response = client.post(
                "https://api.proxyapi.ru/openai/v1/embeddings",
                headers={"Authorization": "Bearer " + KEYS["OPENAI_API_KEY"]},
                json=data,
            )
        record["http"] = response.status_code
        dump(path, record)
        response.raise_for_status()
        path.with_suffix(".raw").write_bytes(response.content)
        obj = response.json()
        record.update(model=obj["model"], usage=obj["usage"])
        dump(path, record)
        for t, item in zip(
            todo, sorted(obj["data"], key=lambda x: x["index"]), strict=True
        ):
            vector = np.array(item["embedding"], dtype=np.float32)
            assert vector.shape == (1536,) and np.isfinite(vector).all()
            np.save(loc / f"{sha(t)}.npy", vector, allow_pickle=False)


def chat(series: str, item: dict[str, str]) -> str:
    loc = ROOT / "calls" / series
    loc.mkdir(exist_ok=True, parents=True)
    path = loc / item["id"]
    if not path.exists():
        with httpx.Client(
            timeout=135,
            headers={
                "Authorization": "Bearer " + KEYS["DEEPSEEK_API_KEY"],
                "Content-Type": "application/json",
            },
        ) as client:
            run_call(item, loc, BUDGET, client)
    request = read(path / "request.json")
    assert [m["content"] for m in request["messages"]] == [item["system"], item["user"]]
    record = read(path / "call.json")
    if record.get("status") != "received":
        raise ValueError(f"{series} {record.get('http')} {record.get('failure')}")
    return (path / "raw.txt").read_bytes().decode("utf-8")


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        items = read(ROOT / "inputs" / f"{name}.json")
        assert all(set(i) == {"id", "question"} for i in items)
        vectorize([i["question"] for i in items])
        print(name, len(items))
