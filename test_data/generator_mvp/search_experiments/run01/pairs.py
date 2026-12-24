import statistics
import sys
from collections import defaultdict

import numpy as np
from profiles import ROOT, dump, read


def paired(values: dict, meta: dict) -> dict:
    groups = defaultdict(list)
    types = defaultdict(list)
    for n, val in values.items():
        groups[meta[n]["episode_group"]].append(val)
        types[meta[n]["type"]].append(val)
    num = np.array([sum(g) for g in groups.values()])
    den = np.array([len(g) for g in groups.values()])
    ids = np.random.default_rng(1225).integers(len(num), size=(10000, len(num)))
    sim = num[ids].sum(axis=1) / den[ids].sum(axis=1)
    return dict(
        mean=statistics.mean(values.values()),
        ci=np.quantile(sim, [0.025, 0.975]).tolist(),
        win=[n for n, x in values.items() if x > 0],
        loss=[n for n, x in values.items() if x < 0],
        tie=sum(x == 0 for x in values.values()),
        groups=dict(groups),
        types={k: dict(n=len(v), mean=statistics.mean(v)) for k, v in types.items()},
        without={
            g: float((num.sum() - a) / (den.sum() - b))
            for g, a, b in zip(groups, num, den)
            if den.sum() > b
        },
    )


def run(split: str) -> None:
    meta = {g["id"]: g for g in read(ROOT / "evaluation" / f"{split}.json")}
    evidence = read(ROOT / "metrics" / f"{split}.json")
    pairs = {}
    for v, y in evidence.items():
        if v == "B0":
            continue
        for w in [
            "B0",
            v.rsplit("_", 1)[0],
            v.removesuffix("_Same").rsplit("_", 1)[0],
            v.removeprefix("Content_"),
            "B0_" + v.removeprefix("Content_"),
            v.replace("Content_Near", "Near"),
            v.replace("Content_Near", "Content"),
            "Content" if v == "LLM" else "B0",
            "Near" if v == "H3" else "B0",
            "Mix" if v in ("LLM", "Content", "RRF") else "B0",
            v.replace("gap", "deep"),
            v.replace("H2", "Fix"),
        ]:
            if w == v or w not in evidence:
                continue
            base = evidence[w]
            delta = {
                n: int(x["ok"]) - int(base["ratings"][n]["ok"])
                for n, x in y["ratings"].items()
            }
            pairs[v + " vs " + w] = dict(
                **paired(delta, meta),
                up=sorted(set(y["found"]) - set(base["found"])),
                down=sorted(set(base["found"]) - set(y["found"])),
            )
    combos = {}
    for x, y, z in [
        ("Content", "B0_H2", "Content_H2"),
        ("Content", "B0_H2_Same", "Content_H2_Same"),
        ("Content", "H3", "Content_H3"),
        ("Content", "Near", "Content_Near"),
        ("Content", "H4", "Content_H4"),
        ("Content_Near", "B0_gap", "Content_Near_gap"),
    ]:
        if z not in evidence:
            continue
        best = max(
            (x, y), key=lambda j: (len(evidence[j]["full"]), evidence[j]["mean"])
        )

        def hit(v: str, n: str) -> int:
            return int(n in evidence[v]["full"])

        ids = evidence["B0"]["ratings"]
        interaction = {n: hit(z, n) - hit(x, n) - hit(y, n) + hit("B0", n) for n in ids}
        a, b, c, d = [set(evidence[i]["found"]) for i in [x, y, z, "B0"]]
        combos[z] = dict(
            best=best,
            vs_best=paired({n: hit(z, n) - hit(best, n) for n in ids}, meta),
            interaction=paired(interaction, meta),
            only_together=sorted(c - a - b - d),
            both_singles=sorted((a & b) - d),
            lost=sorted((a | b | d) - c),
        )
    dump(ROOT / "metrics" / f"{split}_pairs.json", dict(pairs=pairs, combos=combos))
    key = ROOT / "keys" / f"{split}.json"
    if not key.exists():
        return
    mapping = read(key)
    grades = {}
    for p in (ROOT / "grades" / split).glob("*.json"):
        chunk = read(p)
        assert not set(chunk) & set(grades)
        grades.update(chunk)
    print(split, len(grades))
    if grades.keys() != mapping.keys():
        return
    summary = {}
    for metric, negative in [
        ("full", False),
        ("verified", False),
        ("full", True),
        ("critical", False),
        ("critical", True),
    ]:
        rows = defaultdict(lambda: defaultdict(list))
        for k, rating in grades.items():
            n = k.split("-")[0]
            if meta[n]["negative"] != negative:
                continue
            name = mapping[k][4:].rsplit("_", 1)[0]
            rows[name][n].append(int(rating[metric]))
        v = next(i for i in rows if i != "B0")
        sums = {a: {n: sum(xs) for n, xs in arr.items()} for a, arr in rows.items()}
        totals = {a: sum(arr.values()) for a, arr in sums.items()}
        comparison = paired(
            {n: (sums[v][n] - sums["B0"][n]) / 3 for n in sums[v]}, meta
        )
        summary[metric + ("_neg" if negative else "")] = dict(
            totals=totals, counts=sums, **comparison
        )
        print(
            metric,
            negative,
            totals,
            comparison["win"],
            comparison["loss"],
            comparison["ci"],
        )
    dump(ROOT / "metrics" / f"{split}_answers.json", summary)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
