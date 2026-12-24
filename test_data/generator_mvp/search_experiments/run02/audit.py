"""Verify every run-local request, prompt, source projection and grade."""

import hashlib
import statistics

from profiles import ROOT as PREV, read, dump, sha
from tools.agent_eval.generator_replay import request_body, Budget
from evidence import ROOT, gold
from pairs import paired


def verify() -> None:
    ids = [p.stem for p in (ROOT / "checks/live").glob("*.json")]
    assert len(ids) == 76
    arms = read(ROOT / "plan.json")["variants"]
    for n in ids:
        results = read(ROOT / "checks/live" / f"{n}.json")
        assert set(results) == set(arms)
        for v in arms:
            assert results[v]["matched"]
            assert results[v]["sha256"] == sha(
                read(ROOT / "messages" / v / f"{n}.json")["user"]
            )
    calls = {}
    for folder in (ROOT / "calls").iterdir():
        records = []
        for p in folder.iterdir():
            request = read(p / "request.json")
            result = read(p / "call.json")
            assert (
                hashlib.sha256((p / "request.json").read_bytes()).hexdigest()
                == result["request_sha256"]
            )
            assert result["status"] == "received" and (p / "raw.txt").is_file()
            v = folder.name.split("_")[0]
            assert (
                request_body(read(ROOT / "messages" / v / f"{p.name}.json")) == request
            )
            records.append(
                dict(
                    name=p.name,
                    seconds=result["seconds"],
                    **{
                        k: result["usage"][k]
                        for k in ("prompt_tokens", "completion_tokens")
                    },
                )
            )
        calls[folder.name] = dict(
            n=len(records),
            input=sum(x["prompt_tokens"] for x in records),
            output=sum(x["completion_tokens"] for x in records),
            median_seconds=statistics.median(x["seconds"] for x in records),
            max_input=max(x["prompt_tokens"] for x in records),
        )
    totals = Budget(ROOT / "ledger.sqlite", 30).totals()
    assert totals["pending_usd"] == 0 and totals["spent_upper_usd"] <= 30
    assert (
        abs(
            sum(j["input"] * 3e-7 + j["output"] * 1.2e-6 for j in calls.values())
            - totals["spent_upper_usd"]
        )
        < 1e-6
    )
    counts = {}
    for key in (ROOT / "keys").glob("*.json"):
        split = key.stem
        grades = {}
        for path in (ROOT / "grades" / split).glob("*.json"):
            chunk = read(path)
            assert not grades.keys() & chunk.keys()
            grades.update(chunk)
        keys = read(key)
        assert grades.keys() == keys.keys(), (split, len(grades))
        counts[split] = len(keys)
        for code, series in keys.items():
            n = code.rsplit("-", 1)[0]
            item = read(ROOT / "shown" / series / f"{n}.json")
            anon = read(ROOT / "blind" / split / f"{n}.json")
            assert item["answer"] == anon["answers"][code]["answer"]
            assert (
                item["ui"]
                == anon["all_sources"]
                == read(PREV / "retrieval/B0" / f"{n}.json")["ui"]
            )
            assert not grades[code]["verified"] or grades[code]["full"]
    assert sum(n for s, n in counts.items() if not s.endswith("_compact")) == 664
    compact = sum(n for s, n in counts.items() if s.endswith("_compact"))
    assert compact == 156
    assert (
        sum(t["n"] for name, t in calls.items() if not name.endswith("_retry"))
        == 664 + compact // 3
    )
    assert all(
        v["n"] == 76
        for k, v in calls.items()
        if k in ("B0_live", "Scene20", "Graph10", "Mix20", "Both30", "Window30")
    )
    manifest = dict(
        base="5c415c4",
        policy="bf94d9d",
        plan=read(ROOT / "plan.json"),
        selection=read(ROOT / "candidate.json"),
        exploratory=read(ROOT / "compact_plan.json"),
        unique_runs=664 + compact // 3,
        totals=totals,
        counts=counts,
        calls=calls,
        raw=sum(j["n"] for j in calls.values()),
        matched_live=6 * len(ids),
        snapshot=read(ROOT / "checks/live.json")["snapshot_sha256"],
    )
    manifest["hashes"] = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for pat in [
            "*.py",
            "inputs/*.json",
            "checks/*.json",
            "grades/*/*.json",
            "keys/*.json",
            "metrics/*.json",
        ]
        for p in ROOT.glob(pat)
    }
    print(totals, counts, manifest["raw"])
    dump(ROOT / "manifest.json", manifest)


def aggregate() -> None:
    splits = ["dev", "known", "val", "test"]
    methods = read(ROOT / "plan.json")["variants"]
    combined = {}
    labels = {}
    for s in splits:
        labels.update(gold(s))
    for method in methods:
        scores = [read(ROOT / "metrics" / f"{s}_answers.json")[method] for s in splits]
        search = [read(ROOT / "metrics" / f"{s}.json")[method] for s in splits]
        rows = {k: j for table in scores for k, j in table["rows"].items()}
        summary = {
            k: sum(t["summary"][k] for t in scores) for k in scores[0]["summary"]
        }
        summary.update(
            available=sum(len(j["full"]) for j in search),
            reachable=sum(len(j["found"]) for j in search),
            reads=sum(j["reads"] for j in search),
        )
        print(method, summary)
        combined[method] = dict(summary=summary, rows=rows)
    pairs = {}
    for method in methods[1:]:

        def stats(metric: str) -> dict:
            return paired(
                {
                    n: combined[method]["rows"][n][metric]
                    - combined["B0"]["rows"][n][metric]
                    for n, g in labels.items()
                    if not g["negative"]
                },
                labels,
            )

        pairs[method] = {k: stats(k) for k in ("full", "critical", "verified", "hit")}
    dump(ROOT / "metrics/aggregate.json", dict(arms=combined, pairs=pairs))


if __name__ == "__main__":
    aggregate()
    verify()
