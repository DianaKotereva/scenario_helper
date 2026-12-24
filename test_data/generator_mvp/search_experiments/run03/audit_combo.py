"""Verify the frozen run, reconstruct costs and inspect the second retrieval."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path

from combo_io import BASE, HIST, LEDGER, ROOT, cases, dump, read
from compare import POS, score
from profiles import sha

from src.agent.services.search_experiment import union
from src.agent.services.search_gap import PLAN_SYSTEM
from tools.agent_eval.generator_replay import request_body


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit() -> None:
    plan = read(ROOT / "plan.json")
    with sqlite3.connect(LEDGER.path) as db:
        calls = {
            key: (reserve, cost)
            for key, reserve, cost in db.execute("SELECT id,reserved,spent FROM calls")
        }
    raw = Counter()
    failures = {}
    skipped = []
    for p in (ROOT / "calls").glob("*/*/request.json"):
        folder, n = p.parent.parent.name, p.parent.name
        key = folder + "/" + n
        rec = p.parent / "call.json"
        if not rec.exists():
            assert (
                key not in calls
                and (
                    ROOT / "calls" / (folder + "_unreserved") / n / "call.json"
                ).exists()
            )
            skipped.append(key)
            continue
        entry = read(rec)
        assert entry["request_sha256"] == digest(p)
        reserve, spent = calls[key]
        if entry["status"] != "received":
            failures[key] = {"error": entry["failure"], "reserved": reserve / 1e7}
            assert (
                reserve
                and (ROOT / "calls" / (folder + "_transport") / n / "raw.txt").exists()
            )
            continue
        assert (p.parent / "raw.txt").stat().st_size and not reserve
        usage = entry["usage"]
        assert spent == usage["prompt_tokens"] * 3 + usage["completion_tokens"] * 12
        if folder.startswith("answer"):
            method = folder.removeprefix("answer").split("_")[0]
            assert request_body(read(ROOT / "messages" / method / f"{n}.json")) == read(
                p
            )
            raw["answer"] += 1
        elif folder.startswith("plan"):
            method = folder.removeprefix("plan").split("_")[0]
            msg = read(ROOT / "messages" / method / f"{n}.json")
            assert request_body(dict(msg, system=PLAN_SYSTEM)) == read(p)
            raw["plan"] += 1
        else:
            assert folder == "rank" and len(read(p)["messages"]) == 2
            raw["rank"] += 1
    assert sum(raw.values()) + len(failures) == len(calls)
    totals = LEDGER.totals()
    vectors = list((ROOT / "vectors").glob("*.json"))
    for v in vectors:
        assert v.stem == sha(read(v)["request"]["input"][0])
        assert read(v)["usage"] == read(v.with_suffix(".raw"))["usage"]
    vector_reserve = sum(read(p)["reserve"] for p in vectors)
    assert sum(totals.values()) + vector_reserve <= plan["budget_usd"]
    keys = Counter()
    effective = {}
    unique = 0
    grades = 0
    history = read(ROOT / "metrics/answers.json")
    search = read(ROOT / "metrics/search.json")
    additions = {}
    for n in cases():
        card = read(ROOT / "blind" / f"{n}.json")
        mapping = read(ROOT / "keys" / f"{n}.json")
        owners = read(ROOT / "reuse" / f"{n}.json")
        orig = read(HIST / "retrieval/B0" / f"{n}.json")
        assert orig["ui"] == card["all_sources"]
        base = read(BASE / "messages/Scene20" / f"{n}.json")
        assert base == read(ROOT / "messages/Scene20" / f"{n}.json")
        unique += len(set(owners.values()))
        grades += len(card["answers"])
        assert mapping.keys() == owners.keys() == history["answers"].keys()
        assert (
            set(mapping.values())
            == card["answers"].keys()
            == read(ROOT / "grades" / f"{n}.json").keys()
        )
        for v in plan["variants"]:
            data = read(ROOT / "selection" / v / f"{n}.json")
            msg = read(ROOT / "messages" / v / f"{n}.json")
            assert data["hash"] == sha(msg["user"]) and msg["system"] == base["system"]
            if v not in owners:
                continue
            owner = owners[v]
            assert msg == read(ROOT / "messages" / owner / f"{n}.json")
            shown = read(ROOT / "shown" / owner / f"{n}.json")
            assert shown["status"] != "error"
            assert card["answers"][mapping[v]] == {
                k: shown[k] for k in ("answer", "status")
            }
            keys[v] += 1
            usage = effective.setdefault(v, Counter())
            for i, series in enumerate(shown["attempts"]):
                record = next(
                    read(p)
                    for suff in ("", "_unreserved", "_transport")
                    if (
                        p := ROOT / "calls" / (series + suff) / n / "call.json"
                    ).exists()
                )
                if not i:
                    usage["tokens"] += record["usage"]["prompt_tokens"]
                usage["answer_usd"] += (
                    record["usage"]["prompt_tokens"] * 3
                    + record["usage"]["completion_tokens"] * 12
                ) / 1e7
            if n not in POS:
                continue
            truth = POS[n]
            if v == "AdaptiveWindow":
                ids = {x["chapter_id"] for x in truth["spans"]}
                additions[n] = {
                    "all_reference_blocks_already_read": ids.issubset(data["full"]),
                    "expanded_reference_blocks": sorted(
                        ids.intersection(t[0] for t in data["extra"])
                    ),
                }
            if v in ("Gap", "IdentityGap"):
                parent = "Scene20" if v == "Gap" else "Identity"
                initial = read(ROOT / "selection" / parent / f"{n}.json")
                all_spans = [tuple(x["span"]) for x in data["trace"] if x.get("span")]
                deep = score(
                    truth, union(list(map(tuple, initial["intervals"])) + all_spans)
                )
                if deep["yes"] != search[v]["rows"][n]["yes"]:
                    usage.setdefault("if_all_80", []).append(n)
    assert len(set(keys.values())) == 1 and next(iter(keys.values())) == len(cases())
    assert unique == len(list((ROOT / "shown").glob("*/*.json")))
    assert grades == len(
        {(n, code) for n in cases() for code in read(ROOT / "grades" / f"{n}.json")}
    )
    dump(ROOT / "metrics/windows.json", additions)
    stats = {
        "calls": len(calls),
        "successful": raw,
        "unusable": failures,
        "not_sent": skipped,
        "totals": totals,
        "embedding_count": len(vectors),
        "embedding_rub": sum(read(p)["usage"]["cost_rub"] for p in vectors),
        "vector_reserve_usd": vector_reserve,
        "distinct_contexts": unique,
        "judged_texts": grades,
        "scored": keys,
        "equivalent": effective,
    }
    print(json.dumps(stats, ensure_ascii=False))
    files = {
        str(p.relative_to(ROOT)): digest(p)
        for pattern in (
            "*.py",
            "grades/*.json",
            "metrics/*.json",
            "keys/*.json",
            "checks/*.json",
            "reuse/*.json",
            "calls/*/*/raw.txt",
            "vectors/*.raw",
            "plan.json",
            "pytest.log",
        )
        for p in ROOT.glob(pattern)
    }
    dump(ROOT / "manifest.json", {"stats": stats, "hashes": files})


if __name__ == "__main__":
    audit()
