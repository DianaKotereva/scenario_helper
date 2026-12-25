"""Reconcile local pilot files, without importing a model client or using gold in prompts."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from tools.agent_eval.generator_replay import (
    INPUT_RATE, MODEL, OUTPUT_RATE, UNITS, request_body,
)


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition: bool, path: Path) -> None:
    if not condition:
        raise ValueError(f"Inconsistent artifact {path}")


def replay_stage(run: Path, q: str, stage: str, data: dict[str, Any]) -> None:
    """Rebuild the accepted intermediate and its exact downstream context."""
    from src.agent.services.narrative_events import (
        event_prompt, link_prompt, parse_events, parse_links, render_events, render_links,
    )

    loc = run / "calls" / data["attempts"][-1] / q
    require(read(loc / "response.json")["choices"][0]["finish_reason"] == "stop", loc)
    raw = (loc / "raw.txt").read_text(encoding="utf-8")
    case = read(run / f"frozen/{q}.json")
    request = read(loc / "request.json")
    if stage == "links":
        events = read(run / f"parsed/events/{q}.json")
        prompt = link_prompt(case["question"], events)
        parsed = parse_links(raw, events)
        extra = render_links(parsed)
        source, target = "C", "D"
    else:
        book = {int(k): v for k, v in case["book"].items()}
        summaries = {int(k): v for k, v in case["summaries"].items()}
        hints = {int(k): v for k, v in case["hints"].items()} if stage == "events" else None
        prompt = event_prompt(case["question"], book, summaries, hints)
        parsed = parse_events(raw, book, hints)
        extra = render_events(parsed)
        source, target = "A", "C" if hints is not None else "C_text"
    msg = read(run / f"inputs/{stage}/{q}.json")
    require(msg == dict(id=q, **prompt), loc)
    require(request == request_body(msg, request["max_tokens"]), loc)
    # JSON object keys (including numeric block IDs) are always strings.
    serialized = json.loads(json.dumps(parsed, ensure_ascii=False))
    require(data == dict(serialized, id=q, attempts=data["attempts"]), loc)
    base = read(run / f"inputs/{source}/{q}.json")
    result = read(run / f"inputs/{target}/{q}.json")
    require(result == dict(base, user=base["user"] + "\n\n" + extra), loc)


def audit(run: Path, repeats: int = 2) -> dict[str, Any]:
    gold = read(run / "evaluation/gold.json")
    reserve = read(run / "evaluation/holdout.json")
    held = {c for a in reserve["arcs"] for c in a["blocks"]}
    require(not held.intersection(reserve["pilot_blocks_including_previews"]), run)
    require(set(gold) == set(reserve["pilot"]), run)
    totals = dict(cases=len(gold), holdout=len(held), events=0, links=0,
                  answers=0, spans=0, required_nodes=0, required_edges=0)
    pending = []
    for q, ref in gold.items():
        file = run / f"frozen/{q}.json"
        case = read(file)
        require(case["question"] == ref["question"], file)
        require(not held.intersection(case["blocks"]), file)
        story = ref["narrative"]
        nodes = story["events"]
        for edge in story["directed_links"]:
            require(edge["source"] in nodes and edge["target"] in nodes, file)
            totals["required_edges"] += edge["status"] == "required"
        totals["required_nodes"] += sum(
            v["status"] == "required" for v in nodes.values())
        refs = ref["spans"] + story["extra_spans"] + [
            s for group in ref.get("alternatives", []) for s in group["spans"]
        ]
        base = read(run / f"inputs/A/{q}.json")
        for refspan in refs:
            text = case["book"][str(refspan["chapter_id"])]
            quote = text[refspan["start"]:refspan["end"]]
            require(quote == refspan["text"] and quote in base["user"], file)
            totals["spans"] += 1
        h1 = read(run / f"inputs/H1/{q}.json")["user"]
        b = read(run / f"inputs/B/{q}.json")["user"]
        require(b.startswith(base["user"]), file)
        require(len(h1) == len(base["user"]), file)
        offsets = []
        for c in sorted(case["blocks"]):
            passage = f"==== Блок {c} ====\n" + case["book"][str(c)]
            require(h1.count(passage) == base["user"].count(passage) == 1, file)
            offsets.append(h1.index(passage))
            require(case["summaries"][str(c)] in b[len(base["user"]):], file)
        require(offsets == sorted(offsets), file)
        ids = set()
        for stage in ("events", "events_text", "links"):
            path = run / f"parsed/{stage}/{q}.json"
            if not path.exists():
                pending.append(f"{stage}/{q}")
                continue
            data = read(path)
            replay_stage(run, q, stage, data)
            if stage == "links":
                for link in data["links"]:
                    require({link["source"], link["target"]} <= ids, path)
                    totals["links"] += 1
                continue
            for event in data["events"]:
                for span in event["evidence"]:
                    text = case["book"][str(span["block"])]
                    require(text[span["start"]:span["end"]] == span["quote"], path)
                if stage == "events":
                    ids.add(event["id"])
                totals["events"] += 1
        for rep in range(1, repeats + 1):
            for arm in ("A", "B", "H1", "C", "D", "C_text", "Revision"):
                name = f"{arm}_{rep}"
                target = run / f"answers/{name}/{q}.json"
                if not target.exists():
                    pending.append(f"{name}/{q}")
                    continue
                row = read(target)
                source = name if arm == "Revision" else arm
                msg = read(run / f"inputs/{source}/{q}.json")
                if arm == "D":
                    prefix = read(run / f"inputs/C/{q}.json")["user"]
                    require(msg["user"].startswith(prefix), target)
                if arm != "H1":
                    require(msg["user"].startswith(base["user"]), target)
                require(msg["system"] == base["system"], target)
                call = run / "calls" / row["attempts"][-1] / q
                require(read(call / "call.json")["finish_reason"] == "stop", call)
                require(request_body(msg) == read(call / "request.json"), target)
                raw = (call / "raw.txt").read_text(encoding="utf-8").strip()
                if raw.startswith("```"):
                    raw = raw.strip("`").strip().removeprefix("json").strip()
                require(row["answer"] == json.loads(raw)["final_answer"].strip(), target)
                totals["answers"] += 1
    costs: dict[str, int] = {}
    if (run / "ledger.sqlite").exists():
        with sqlite3.connect(run / "ledger.sqlite") as db:
            rows = db.execute("SELECT id, reserved, spent FROM calls").fetchall()
            cap = db.execute("SELECT amount FROM limits").fetchone()[0]
        for key, reserved, spent in rows:
            loc = run / "calls" / key
            data = (loc / "request.json").read_bytes()
            record = read(loc / "call.json")
            require(hashlib.sha256(data).hexdigest() == record["request_sha256"], loc)
            if record["status"] == "received":
                response = read(loc / "response.json")
                raw = response["choices"][0]["message"]["content"]
                require(raw.encode("utf-8") == (loc / "raw.txt").read_bytes(), loc)
                require(response["model"] == MODEL, loc)
                usage = response["usage"]
                require(spent == usage["prompt_tokens"] * INPUT_RATE
                        + usage["completion_tokens"] * OUTPUT_RATE, loc)
            else:
                require(reserved > 0, loc)
            stage = key.split("/")[0].rsplit("_", 1)[0]
            costs[stage] = costs.get(stage, 0) + spent + reserved
        require(sum(costs.values()) <= cap, run)
    return dict(totals=totals, outstanding=pending,
                upper_usd={k: v / UNITS for k, v in costs.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    result = audit(args.run, args.repeats)
    print(json.dumps(result, indent=2, ensure_ascii=False))
