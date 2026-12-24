"""Score observed book intervals separately from generation and UI."""

from pathlib import Path
import statistics
from profiles import ROOT as PREV, read, dump
from scores import score
from pairs import paired

ROOT = Path(__file__).resolve().parent


def gold(split: str) -> dict:
    result = {i["id"]: i for i in read(PREV / "evaluation" / f"{split}.json")}
    for ext in ("negative", "supplement"):
        p = PREV / "evaluation" / f"{split}_{ext}.json"
        if not p.exists():
            continue
        for item in read(p):
            if ext == "negative":
                result[item["id"]] = item
            else:
                result[item["id"]].setdefault("alternatives", []).append(item)
    return result


def review(split: str) -> None:
    labels = {k: g for k, g in gold(split).items() if not g["negative"]}
    traces = read(PREV.parents[1] / "search_01/trace.json") if split == "dev" else {}
    old = read(PREV.parents[1] / "search_01/sim.json")["results"] if traces else {}
    results = {}
    for v in read(ROOT / "plan.json")["variants"]:
        items = {}
        for n, g in labels.items():
            data = read(ROOT / "selection" / v / f"{n}.json")
            intervals = data["intervals"]
            if traces:
                anchors = [
                    h
                    for h in traces[n]["anchors"]
                    if any(
                        c == h["chapter_id"] and a <= h["start"] and b >= h["end"]
                        for c, a, b in intervals
                    )
                ]
                method = {
                    "B0": "reference",
                    "Graph10": "first_then_graph_10",
                    "Mix20": "mixed_20",
                }.get(v)
                if method:
                    assert (
                        data["full"] == old[n][method]["blocks"]
                        and len(anchors) == old[n][method]["hits"]
                    ), (v, n)
            items[n] = dict(
                **score(g, intervals),
                reads=len(data["full"]),
                legacy=len(anchors) if traces else None,
                chars=data["chars"],
            )
        complete = [n for n, i in items.items() if i["ok"]]
        found = [
            f"{n}:{k}"
            for n, i in items.items()
            for k, value in enumerate(i["details"])
            if value == 2
        ]
        base = results.get("B0", {}).get("found", found)
        results[v] = dict(
            full=complete,
            found=found,
            legacy=sum(i["legacy"] or 0 for i in items.values()),
            reads=sum(i["reads"] for i in items.values()),
            avg_chars=round(statistics.mean(i["chars"] for i in items.values())),
            macro=statistics.mean(i["yes"] / i["count"] for i in items.values()),
            up=[x for x in found if x not in base],
            down=[x for x in base if x not in found],
            items=items,
        )
        z = results[v]
        print(
            split,
            v,
            len(complete),
            len(found),
            z["legacy"],
            z["reads"],
            z["avg_chars"],
            z["up"],
            z["down"],
        )
    comparisons = {}
    for a in results:
        for b in results:
            if a == b:
                continue
            av, bv = results[a], results[b]
            comparisons[a + " vs " + b] = dict(
                **paired(
                    {n: int(n in av["full"]) - int(n in bv["full"]) for n in labels},
                    labels,
                ),
                up=sorted(set(av["found"]) - set(bv["found"])),
                down=sorted(set(bv["found"]) - set(av["found"])),
            )
    dump(ROOT / "metrics" / f"{split}.json", results)
    dump(ROOT / "metrics" / f"{split}_pairs.json", comparisons)


if __name__ == "__main__":
    for s in ("dev", "known", "val", "test"):
        review(s)
