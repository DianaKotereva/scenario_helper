"""Paired changes with question repetitions as measurements, not new examples."""

from evidence import ROOT, gold
from profiles import read, dump
from pairs import paired


def combined(tag: str) -> None:
    labels = {}
    groups = {}
    for s in ("dev", "known", "test"):
        labels.update(gold(s))
        for method, table in read(ROOT / "metrics" / f"{s}_{tag}_answers.json").items():
            groups.setdefault(method, {}).update(table["rows"])
    totals = {}
    for method, rows in groups.items():
        totals[method] = {
            metric: sum(
                row[metric] for n, row in rows.items() if not labels[n]["negative"]
            )
            for metric in ("full", "verified", "critical", "hit")
        }
    pairs = {}
    for method, rows in groups.items():
        for base in groups:
            if method == base:
                continue
            pair = method + " vs " + base
            pairs[pair] = {}
            for k in ("full", "verified", "critical", "hit"):
                values = {
                    n: (row[k] - groups[base][n][k]) / len(row["answers"])
                    for n, row in rows.items()
                    if not labels[n]["negative"]
                }
                pairs[pair][k] = paired(values, labels)
    print(tag, totals)
    dump(ROOT / "metrics" / f"combined_{tag}.json", dict(totals=totals, pairs=pairs))


if __name__ == "__main__":
    combined("rep")
    combined("compact")
