"""Validate fixture integrity, not extraction quality or semantic gold completeness.

Usage: python test_data/prompt_baskets/validate.py
No LLM calls, production mutations, or name-specific scoring.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_evidence(item: dict[str, Any], chunks: dict[str, Any]) -> None:
    chunk = chunks[item["chunk_id"]]
    require(0 <= item["start_char"] < item["end_char"] <= len(chunk["text"]),
            "Evidence offsets out of range")
    require(chunk["text"][item["start_char"]:item["end_char"]] == item["quote"],
            "Evidence does not match text")
    for key in ("source_id", "chapter_id"):
        require(item[key] == chunk[key], f"Evidence {key} mismatch")


def check_identity(node: dict[str, Any]) -> None:
    require(node["name_status"] in {"named", "unresolved"}, "Invalid name status")
    require(isinstance(node["main_name"], str) and bool(node["main_name"].strip()),
            "Missing main_name")
    require(isinstance(node["alt_names"], list), "Invalid aliases")
    require(all(isinstance(alias, str) and alias.strip() for alias in node["alt_names"]),
            "Empty alias")
    require(len(set(node["alt_names"])) == len(node["alt_names"]), "Duplicate alias")
    require(node["main_name"] not in node["alt_names"], "Redundant alias")
    require(node["classification"] in
            {"персонаж", "место", "организация", "термин", "сила природы"},
            "Invalid classification")
    if node["name_status"] == "unresolved":
        require(node["main_name"].startswith("anon:"), "Anonymous node needs a technical ID")
        require(not node["alt_names"], "Unresolved name cannot have aliases")
    else:
        require(not node["main_name"].startswith("anon:"), "Named node has technical main_name")


def validate(folder: Path) -> dict[str, Any]:
    project = folder.parents[1]
    totals: Counter[str] = Counter()
    seen_cases: set[str] = set()
    seen_facts: set[str] = set()
    cached_sources: dict[str, list[dict[str, Any]]] = {}
    file_hashes: dict[str, str] = {}
    for filename in ("extraction.json", "merge.json"):
        raw = (folder / filename).read_text(encoding="utf-8")
        file_hashes[filename] = sha256(raw)
        basket = json.loads(raw)
        require(basket["schema_version"] == "1.0", "Unknown schema")
        for case in basket["cases"]:
            cid = case["case_id"]
            require(cid not in seen_cases, f"Duplicate case {cid}")
            seen_cases.add(cid)
            chunks = {c["chunk_id"]: c for c in case["input"]["chunks"]}
            require(len(chunks) == len(case["input"]["chunks"]), "Duplicate chunks")
            require(bool(chunks), f"Missing chunks for {cid}")
            for c in chunks.values():
                require(c["sha256"] == sha256(c["text"]), f"Chunk hash mismatch: {cid}")
                origin = c["origin"]
                if origin["kind"] == "book_excerpt":
                    key = origin["file"]
                    source = (project / key).resolve()
                    require(source.is_relative_to(project.resolve()), "Source outside project")
                    if key not in cached_sources:
                        cached_sources[key] = json.loads(source.read_text(encoding="utf-8"))
                    text = next(row["text"] for row in cached_sources[key]
                                if row["source_id"] == origin["source_id"])
                    require(sha256(text) == origin["chapter_sha256"], "Source chapter changed")
                    require(text[origin["start_char"]:origin["end_char"]] == c["text"],
                            "Book excerpt changed")
            if basket["basket_type"] == "extraction":
                totals["extraction_cases"] += 1
                totals[f"extraction_{next(iter(chunks.values()))['origin']['kind']}"] += 1
                nodes = case["gold"]["nodes"]
                require(len({n["node_id"] for n in nodes}) == len(nodes), "Duplicate node ID")
                for n in nodes:
                    check_identity(n)
                    totals["gold_nodes"] += 1
                    totals["unresolved_nodes"] += int(n["name_status"] == "unresolved")
                    for mention in n["mentions"]:
                        check_evidence(mention, chunks)
                    for fact in n["actions"]:
                        require(fact["fact_id"] not in seen_facts, "Duplicate fact ID")
                        seen_facts.add(fact["fact_id"])
                        require(bool(fact["description"].strip()), "Empty description")
                        require(bool(fact["evidence"]), "Missing fact evidence")
                        for ev in fact["evidence"]:
                            check_evidence(ev, chunks)
                            require(fact["source_id"] == ev["source_id"] and
                                    fact["chapter_id"] == ev["chapter_id"], "Fact source mismatch")
                        totals["gold_facts"] += 1
            else:
                totals["merge_cases"] += 1
                verdict = case["gold"]["verdict"]
                require(verdict in basket["verdicts"], "Unknown verdict")
                require(case["gold"]["merge"] == (verdict == "merge"), "Inconsistent verdict")
                require(bool(case["gold"]["reasoning"]), "Missing reasoning")
                require(bool(case["gold"]["evidence"]), "Missing merge evidence")
                for key in ("object_a", "object_b"):
                    o = case["input"][key]
                    check_identity(o)
                    require(bool(o["description"]) and bool(o["actions"]), "Missing object details")
                    require(bool(o["chunk_ids"]) and all(k in chunks for k in o["chunk_ids"]),
                            "Missing object source")
                require(case["input"]["object_a"]["object_id"] !=
                        case["input"]["object_b"]["object_id"], "Same input object ID")
                for ev in case["gold"]["evidence"]:
                    check_evidence(ev, chunks)
                totals[f"verdict_{verdict}"] += 1
    return {"status": "passed", "checks": "Structure, source hashes, exact quote spans, IDs, source alignment, verdict consistency. Semantic completeness is manually reviewed, not proven by this validator.",
            "counts": dict(totals), "sha256_utf8_text": file_hashes}


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    result = validate(directory)
    (directory / "validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True, indent=2))
