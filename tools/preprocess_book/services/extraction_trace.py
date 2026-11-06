"""Durable per-attempt evidence, written before any extraction parsing."""
from __future__ import annotations

import asyncio
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Callable
from uuid import uuid4

from openai import APIConnectionError, APIStatusError
from pydantic import BaseModel


extraction_context: ContextVar[dict[str, Any]] = ContextVar(
    "extraction_context", default={}
)


def json_value(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if hasattr(value, "to_messages"):
        return [json_value(message) for message in value.to_messages()]
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class ExtractionTraceError(OSError):
    """Required evidence could not be persisted; do not silently continue."""


def trace_directory() -> Path:
    explicit = os.getenv("PREPROCESS_LLM_TRACE_DIR")
    if explicit:
        return Path(explicit) / "extraction"
    configured = extraction_context.get().get("trace_dir")
    if configured:
        return Path(configured)
    from tools.preprocess_book.config.preprocess_settings import RESULTS_DIR
    return RESULTS_DIR / "_extraction_traces"


def save_record(directory: Path, filename: str, value: Any) -> None:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / filename
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(json_value(value), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(path)
    except OSError as exc:
        raise ExtractionTraceError("Cannot persist extraction evidence") from exc


def _setup(agent: Any, prompt: Any) -> tuple[dict[str, Any], Any, int]:
    messages = json_value(prompt)
    request_hash = hashlib.sha256(
        json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    model = agent.llm
    retries = int(getattr(model, "max_retries", 0) or 0)
    # Expose SDK transport retries as separate recorded attempts.
    if retries and hasattr(model, "model_copy"):
        updates: dict[str, Any] = {"max_retries": 0}
        for root_name, resource_name in (
            ("root_client", "client"), ("root_async_client", "async_client"),
        ):
            root = getattr(model, root_name, None)
            if root is not None:
                client = root.with_options(max_retries=0)
                updates[root_name] = client
                updates[resource_name] = client.chat.completions
        model = model.model_copy(update=updates)
    else:
        retries = 0
    params = {
        key: getattr(model, key, None)
        for key in (
            "model_name", "model", "temperature", "max_tokens", "seed",
            "top_p", "frequency_penalty", "presence_penalty", "stop",
            "reasoning_effort", "n",
        )
    }
    return {
        "call_id": uuid4().hex,
        "request_sha256": request_hash,
        "class": type(agent).__name__,
        "messages": messages,
        "parameters": params,
        "context": extraction_context.get(),
    }, model, retries


def _retryable(exc: Exception) -> bool:
    return isinstance(exc, APIConnectionError) or (
        isinstance(exc, APIStatusError)
        and (exc.status_code in (408, 409, 429) or exc.status_code >= 500)
    )


def _attempt(base: dict[str, Any], number: int) -> tuple[Path, dict[str, Any]]:
    directory = trace_directory() / base["call_id"] / str(number)
    record = dict(base, attempt=number, started_utc=datetime.now(timezone.utc).isoformat())
    save_record(directory, "request.json", record)
    return directory, record


def _finish(directory: Path, raw: Any, process: Callable[[Any], Any]) -> Any:
    # This write must complete before process can mutate or reject the response.
    save_record(directory, "response.json", {
        "raw_content": getattr(raw, "content", raw),
        "message": json_value(raw),
    })
    try:
        result = process(raw)
    except Exception as exc:
        save_record(directory, "parse_error.json", {"type": type(exc).__name__, "error": str(exc)})
        raise
    save_record(directory, "parsed.json", result)
    return result


def invoke_recorded(agent: Any, prompt: Any, process: Callable[[Any], Any]) -> Any:
    base, model, retries = _setup(agent, prompt)
    for attempt in range(1, retries + 2):
        directory, _ = _attempt(base, attempt)
        try:
            raw = model.invoke(prompt)
        except Exception as exc:
            save_record(directory, "error.json", {"type": type(exc).__name__, "error": str(exc)})
            if attempt <= retries and _retryable(exc):
                time.sleep(min(0.5 * 2 ** (attempt - 1), 3))
                continue
            raise
        return _finish(directory, raw, process)


async def ainvoke_recorded(agent: Any, prompt: Any, process: Callable[[Any], Any]) -> Any:
    base, model, retries = _setup(agent, prompt)
    for attempt in range(1, retries + 2):
        directory, _ = _attempt(base, attempt)
        try:
            raw = await model.ainvoke(prompt)
        except Exception as exc:
            save_record(directory, "error.json", {"type": type(exc).__name__, "error": str(exc)})
            if attempt <= retries and _retryable(exc):
                await asyncio.sleep(min(0.5 * 2 ** (attempt - 1), 3))
                continue
            raise
        return _finish(directory, raw, process)
