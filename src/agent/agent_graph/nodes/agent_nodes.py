"""
Agent graph nodes for ReAct-style orchestration.
"""

import logging
from itertools import zip_longest
from copy import deepcopy
from typing import Any, Dict, Iterable, List

import src.config.settings as settings
from src.agent.agent_graph.constants import AgentDefaults, NextStep
from src.agent.agent_graph.states.agent_state import AgentState
from src.agent.prompts import answer_agent, retrieve_agent
from src.agent.prompts.final_answer_prompt import AnswerFormatError
from src.agent.prompts.output_models import FinalAnswerOutput
from src.agent.services.expanded_reading import INITIAL_READS, scene20_followup
from src.agent.services.scene_context import scene_context
from src.utils.snapshot_source import snapshot, snapshot_mode

logger = logging.getLogger(__name__)


def _merge_unique_ints(existing: Iterable[int], new_values: Iterable[int]) -> List[int]:
    out = {int(v) for v in existing if isinstance(v, int)}
    out.update(int(v) for v in new_values if isinstance(v, int))
    return sorted(out)


def _merge_unique_strs(existing: Iterable[str], new_values: Iterable[str]) -> List[str]:
    out = {str(v) for v in existing if isinstance(v, str) and str(v).strip()}
    out.update(str(v) for v in new_values if isinstance(v, str) and str(v).strip())
    return sorted(out)


def _initialize_default_values(state: AgentState) -> AgentState:
    defaults: Dict[str, Any] = {
        "max_n_iterations": settings.MAX_N_ITERATIONS,
        "n_iteration": AgentDefaults.N_ITERATION,
        "user_question": AgentDefaults.USER_QUESTION,
        "thoughts": deepcopy(AgentDefaults.THOUGHTS),
        "context": deepcopy(AgentDefaults.CONTEXT),
        "questions": deepcopy(AgentDefaults.QUESTIONS),
        "final_answer": AgentDefaults.FINAL_ANSWER,
        "stop": AgentDefaults.STOP,
        "retrieval_trace": [],
        "requested_chapter_ids": [],
        "read_chapter_ids": [],
        "missing_chapter_ids": [],
        "graph_chapter_ids": [],
        "failed_tools": [],
        "source_fragments": [],
        "scene_trace": [],
        "plan": [],
        "pending_tool_call": {},
        "tool_calls": [],
        "observations": [],
        "hints": {
            "chapter_ids": [],
            "source_ids": [],
            "entity_ids": [],
            "entity_name_tokens": [],
            "entity_names": [],
        },
        "evidence": [],
        "react_iteration": 0,
        # Relax ReAct budget: allow extra exploration before final answer.
        # This keeps chapter fetch guaranteed while allowing additional cycles.
        "react_max_iterations": max(int(getattr(settings, "MAX_N_ITERATIONS", 2)) + 6, 8),
        "route_reason": "",
        "final_ready": False,
        "last_tool_name": None,
        "last_tool_result": {},
        "next_step": NextStep.SEARCH.value,
    }

    for key, value in defaults.items():
        if key not in state:
            state[key] = deepcopy(value) if isinstance(value, (dict, list)) else value
    return state


def _validate_state(state: AgentState) -> None:
    question = str(state.get("user_question", "")).strip()
    if not question:
        raise ValueError("user_question is required in state")
    state["user_question"] = question


def planner_node(state: AgentState) -> AgentState:
    state = _initialize_default_values(state)
    _validate_state(state)

    state["plan"] = [
        "semantic_search",
        "deterministic_entity_search",
        "deterministic_graph_expand",
        "fulltext_keyword_search",
        "chapter_fetch_if_needed",
        "final_answer",
    ]

    if not state.get("tool_calls") and not state.get("final_ready"):
        state["pending_tool_call"] = {
            "tool_name": "semantic_search",
            "input": {
                "query": state["user_question"],
                "hints": state.get("hints", {}),
                "k": settings.PHASE_A_RECALL_K,
            },
        }
        state["route_reason"] = "bootstrap React plan with semantic_search"
    return state


def _prepare_next_tool_call(state: AgentState) -> None:
    if state.get("final_ready"):
        state["pending_tool_call"] = {}
        state["route_reason"] = "final_ready already set"
        return

    if state.get("react_iteration", 0) >= state.get("react_max_iterations", 8):
        state["final_ready"] = True
        state["pending_tool_call"] = {}
        state["route_reason"] = "react iteration limit reached"
        return

    hints = state.get("hints", {}) or {}
    tool_calls = state.get("tool_calls", []) or []
    used_tool_names = {str(tc.get("tool_name", "")) for tc in tool_calls}

    if not tool_calls:
        tool_name = "semantic_search"
        tool_input = {
            "query": state["user_question"],
            "hints": hints,
            "k": settings.PHASE_A_RECALL_K,
        }
        reason = "no tool calls yet"
    elif "deterministic_entity_search" not in used_tool_names:
        tool_name = "deterministic_entity_search"
        tool_input = {
            "query": state["user_question"],
            "hints": hints,
            "top_k": settings.PHASE_B_MAX_ENTITIES,
        }
        reason = "semantic hints collected"
    elif "deterministic_graph_expand" not in used_tool_names:
        tool_name = "deterministic_graph_expand"
        tool_input = {
            "query": state["user_question"],
            "hints": hints,
            "depth": 1,
            "limits": {
                "max_entities": settings.PHASE_B_MAX_ENTITIES,
                "max_relations": settings.PHASE_B_MAX_RELATIONS,
                "max_chapters": settings.PHASE_B_MAX_CHAPTERS,
            },
        }
        reason = "entity candidates available"
    elif "fulltext_keyword_search" not in used_tool_names:
        tool_name = "fulltext_keyword_search"
        tool_input = {
            "query": state["user_question"],
            "hints": hints,
            "max_hits": max(10, int(getattr(settings, "MAX_CHAPTERS_IN_CONTEXT", 10))),
        }
        reason = "coverage safety-net over raw chapter texts"
    else:
        # Both policies perform at most one follow-up after graph expansion.
        if state.get("last_tool_name") in {"chapter_fetch", "chapter_lookup"}:
            state["final_ready"] = True
            state["pending_tool_call"] = {}
            state["route_reason"] = "follow-up reading complete"
            return
        already_requested = set(state["requested_chapter_ids"])
        followup = None
        if settings.SCENE20_ENABLED and state.get("snapshot_mode") == "full":
            try:
                followup = scene20_followup(
                    state["user_question"], state["observations"], snapshot()[1],
                )
            except (KeyError, TypeError, ValueError) as exc:
                logger.warning("Scene20 unavailable, using graph follow-up: %s", exc)
        if followup is None:
            ids = [
                cid for cid in state["graph_chapter_ids"]
                if cid not in already_requested
            ][:max(0, settings.MAX_CHAPTERS_IN_CONTEXT)]
            reason = "ground new graph sources"
        else:
            ids = [cid for cid in followup if cid not in already_requested]
            reason = "Scene20: read ranked episode sources"
        state["reading_policy"] = "Scene20" if followup is not None else "graph"
        if not ids:
            state["final_ready"] = True
            state["pending_tool_call"] = {}
            state["route_reason"] = "no new sources within reading budget"
            return
        tool_name = "chapter_fetch"
        tool_input = {"chapter_ids": ids, "max_chapters": len(ids)}

    state["pending_tool_call"] = {"tool_name": tool_name, "input": tool_input}
    state["route_reason"] = reason


def tool_router_node(state: AgentState) -> AgentState:
    state = _initialize_default_values(state)
    _validate_state(state)

    if not state.get("pending_tool_call"):
        _prepare_next_tool_call(state)

    if state.get("final_ready"):
        state["next_step"] = NextStep.ANSWER.value
    else:
        state["next_step"] = NextStep.SEARCH.value
    return state


def cond_edge_tool_router(state: AgentState) -> str:
    if state.get("final_ready"):
        return "final_answer_node"
    pending = state.get("pending_tool_call") or {}
    if pending.get("tool_name"):
        return "tool_exec_node"
    return "final_answer_node"


def tool_exec_node(state: AgentState) -> AgentState:
    state = _initialize_default_values(state)
    _validate_state(state)

    pending = state.get("pending_tool_call") or {}
    tool_name = pending.get("tool_name")
    tool_input = pending.get("input") or {}

    if not tool_name:
        state["final_ready"] = True
        state["route_reason"] = "empty pending tool call"
        return state

    _run_tool(state, tool_name, tool_input, state.get("route_reason", ""))
    state["react_iteration"] += 1
    state["pending_tool_call"] = {}
    return state


def _run_tool(
    state: AgentState, name: str, params: Dict[str, Any], reason: str
) -> None:
    # Freeze input before observe_node merges the tool's hints into state.
    sent = deepcopy(params)
    try:
        result = retrieve_agent.run_tool(tool_name=name, **deepcopy(sent))
        if not isinstance(result, dict):
            raise TypeError("Invalid tool result")
    except Exception as exc:
        logger.exception("Tool failed: %s", name)
        result = {"error": type(exc).__name__, "selected_items": []}
    state["last_tool_result"] = {**result, "tool_name": name, "input": sent}
    state["last_tool_name"] = name
    state["route_reason"] = reason
    state["tool_calls"].append({
        "iteration": len(state["tool_calls"]) + 1,
        "tool_name": name,
        "input": sent,
        "latency_ms": result.get("latency_ms", 0.0),
        "route_reason": reason,
    })


def _append_context_from_tool(state: AgentState, tool_name: str, context: Dict[str, Any]) -> None:
    chunks: List[str] = []
    for key in [
        "nodes_texts",
        "rel_texts",
        "quote_texts",
        "sums_texts",
        "entities_text",
        "relations_text",
        "chapters_text",
        "fulltext_hits_text",
    ]:
        value = context.get(key)
        if isinstance(value, str) and value.strip():
            chunks.append(f"[{tool_name}:{key}]\n{value.strip()}")
    if not chunks:
        return
    state.setdefault("context", []).append({tool_name: "\n\n".join(chunks)})


def pre_react_bootstrap_node(state: AgentState) -> AgentState:
    """Collect initial sources, keeping other editions out of a degraded run."""
    state = _initialize_default_values(state)
    _validate_state(state)
    if state.get("bootstrap_done"):
        return state
    state["bootstrap_done"] = True
    state["snapshot_mode"] = snapshot_mode()
    full = state["snapshot_mode"] == "full"
    if not full:
        state["failed_tools"].append("snapshot")
        state["final_ready"] = True
        if state["snapshot_mode"] == "unavailable":
            return state

    def execute(name: str, reason: str, **params: Any) -> List[int]:
        _run_tool(state, name, params, reason)
        observe_node(state)
        hints = state["observations"][-1].get("hints") or {}
        return [v for v in hints.get("chapter_ids", []) if isinstance(v, int)]

    query = state["user_question"]
    semantic_ids = execute(
        "semantic_search", "semantic graph retrieval",
        query=query, hints=state["hints"], k=settings.PHASE_A_RECALL_K,
    ) if full else []
    limit = INITIAL_READS if settings.SCENE20_ENABLED else max(
        INITIAL_READS, settings.MAX_CHAPTERS_IN_CONTEXT * 2,
    )
    fulltext_ids = execute(
        "fulltext_keyword_search", "literal text evidence",
        query=query, hints=state["hints"], max_hits=max(20, limit),
    )
    # Alternate ranked sources before clipping: a frequent word can otherwise
    # consume the entire reading budget, even with a top semantic match.
    ids = list(dict.fromkeys(
        cid for pair in zip_longest(fulltext_ids, semantic_ids)
        for cid in pair if cid is not None
    ))[:limit]
    if ids and full:
        execute("chapter_fetch", "read initial sources", chapter_ids=ids, max_chapters=limit)
    if ids:
        execute(
            "async_chapter_analysis", "parallel chapter evidence",
            query=query, chapter_ids=ids, max_hits_per_chapter=3, workers=min(12, len(ids)),
        )
    return state


def _record_sources(state: AgentState, result: Dict[str, Any]) -> None:
    name = result["tool_name"]
    selected = result.get("selected_items") or []
    if result.get("error") or result.get("failed_ids"):
        state["failed_tools"] = _merge_unique_strs(state["failed_tools"], [name])
    if name == "semantic_search":
        state["source_fragments"].extend(result.get("source_fragments") or [])
    elif name in {"chapter_lookup", "chapter_fetch"}:
        ids = result.get("input", {}).get("chapter_ids") or []
        read = [
            row["chapter_id"] for row in selected
            if isinstance(row, dict) and row.get("chapter_id") in ids
            and (row.get("snippet") or (result.get("context") or {}).get("chapters_text"))
        ]
        requested = list(dict.fromkeys(state["requested_chapter_ids"] + ids))
        state["requested_chapter_ids"] = requested
        state["read_chapter_ids"] = list(dict.fromkeys(state["read_chapter_ids"] + read))
        state["missing_chapter_ids"] = [
            cid for cid in requested if cid not in state["read_chapter_ids"]
        ]
    elif name in {"deterministic_graph_expand", "deterministic_entity_search"}:
        # Traversal can append relations after the chapter hint list was capped.
        rows = (selected.get("relations", []) + selected.get("chapters", [])
                if isinstance(selected, dict) else selected)
        graph_ids = [
            row["chapter_id"] if isinstance(row.get("chapter_id"), int) else row.get("source_id")
            for row in rows if isinstance(row, dict)
        ]
        previous = set(result.get("input", {}).get("hints", {}).get("chapter_ids", []))
        hints = result.get("hints") or {}
        graph_ids.extend(cid for cid in hints.get("chapter_ids", []) if cid not in previous)
        state["graph_chapter_ids"] = list(dict.fromkeys(
            cid for cid in graph_ids + state["graph_chapter_ids"] if isinstance(cid, int)
        ))
    elif name in {"fulltext_keyword_search", "async_chapter_analysis"}:
        for hit in selected:
            if "start" not in hit or "end" not in hit:
                continue
            fragment = {k: hit[k] for k in ("chapter_id", "field", "start", "end", "snippet")}
            fragment["matched_keywords"] = hit.get("matched_keywords", [])
            if fragment not in state["source_fragments"]:
                state["source_fragments"].append(fragment)


def observe_node(state: AgentState) -> AgentState:
    state = _initialize_default_values(state)

    result = state.get("last_tool_result")
    state["last_tool_result"] = {}
    if not isinstance(result, dict) or not result.get("tool_name"):
        return state
    _record_sources(state, result)

    tool_name = str(result.get("tool_name", "unknown"))
    state.setdefault("observations", []).append(result)

    hints = result.get("hints") or {}
    state_hints = state.setdefault("hints", {})
    state_hints["chapter_ids"] = _merge_unique_ints(state_hints.get("chapter_ids", []), hints.get("chapter_ids", []))
    state_hints["source_ids"] = _merge_unique_ints(state_hints.get("source_ids", []), hints.get("source_ids", []))
    state_hints["entity_ids"] = _merge_unique_strs(state_hints.get("entity_ids", []), hints.get("entity_ids", []))
    state_hints["entity_name_tokens"] = _merge_unique_strs(state_hints.get("entity_name_tokens", []), hints.get("entity_name_tokens", []))
    state_hints["entity_names"] = _merge_unique_strs(state_hints.get("entity_names", []), hints.get("entity_names", []))

    context = result.get("context") or {}
    if isinstance(context, dict):
        # source_ids from semantic context
        state_hints["source_ids"] = _merge_unique_ints(state_hints.get("source_ids", []), context.get("source_ids", []))
        _append_context_from_tool(state, tool_name, context)

    selected_items = result.get("selected_items")
    state.setdefault("retrieval_trace", []).append(
        {
            "query": state.get("user_question", ""),
            "phases": [
                {
                    "phase": tool_name,
                    "query": state.get("user_question", ""),
                    "input_hints": result.get("input", {}).get("hints", {}),
                    "selected_items": selected_items or [],
                    "error": result.get("error"),
                    "failed_ids": result.get("failed_ids", []),
                    "rejected_items": result.get("rejected_items", []),
                    "reason": state.get("route_reason", ""),
                    "latency_ms": result.get("latency_ms", 0.0),
                }
            ],
        }
    )

    counts = (
        {key: len(rows) for key, rows in selected_items.items() if isinstance(rows, list)}
        if isinstance(selected_items, dict)
        else {"items": len(selected_items or [])}
    )
    evidence_item = {
        "tool_name": tool_name,
        "selected_count": sum(counts.values()),
        "selected_counts": counts,
        "latency_ms": result.get("latency_ms", 0.0),
    }
    state.setdefault("evidence", []).append(evidence_item)

    return state


def final_answer_node(state: AgentState) -> AgentState:
    state = _initialize_default_values(state)
    _validate_state(state)

    state["stop"] = True
    failed = bool(state["failed_tools"] or state["missing_chapter_ids"])
    if not state["context"]:
        state["answer_status"] = "error" if failed else "no_evidence"
        state["final_answer"] = (
            "Не удалось получить материалы книги. Проверьте доступность источников."
            if failed else "В доступных материалах книги не нашлось подтверждений для ответа."
        )
        return state
    try:
        material = state["context"]
        if settings.GENERATOR_SCENES:
            material, state["scene_trace"] = scene_context(
                state["user_question"], material, state["observations"],
                snapshot()[1]["chapters"],
                radius=settings.GENERATOR_SCENE_RADIUS,
                max_chars=settings.GENERATOR_SCENE_CHARS,
            )
        arguments = {
            "user_question": state["user_question"],
            "thoughts": state.get("thoughts", []),
            "context": material,
        }
        try:
            result = answer_agent.invoke(**arguments)
        except AnswerFormatError:
            logger.warning("Invalid answer JSON, retrying once on unchanged input")
            result = answer_agent.invoke(**arguments)
        if not isinstance(result, FinalAnswerOutput):
            result = FinalAnswerOutput.model_validate(result)
        status = "ok" if result.has_evidence else "no_evidence"
        result = result.final_answer
        state["answer_status"] = "partial" if failed else status
        state["final_answer"] = result.strip()
        if failed:
            notice = (
                "Граф недоступен. Ответ основан только на тексте книги."
                if state.get("snapshot_mode") == "text_only"
                else "Часть источников недоступна. Ответ может быть неполным."
            )
            state["final_answer"] = notice + "\n\n" + state["final_answer"]
    except Exception:
        logger.exception("Answer generation failed")
        state["answer_status"] = "error"
        state["final_answer"] = "Не удалось сформировать ответ. Попробуйте ещё раз."
    return state


# Backward-compatible wrappers for existing imports/tests.
def reasoning_node(state: AgentState) -> AgentState:
    return planner_node(state)


def search_node(state: AgentState) -> AgentState:
    state = tool_router_node(state)
    if not state.get("final_ready"):
        state = tool_exec_node(state)
        state = observe_node(state)
    return state


def cond_edge_reasoner(state: AgentState) -> str:
    if state.get("final_ready"):
        return "final_answer_node"
    return "search_node"
