"""Post-hoc sensitivity only. No generation or tuning of the frozen arms."""

from prepare import ROOT, PREV, book, summaries
from profiles import read, dump
from src.agent.services.search_experiment import size
from src.agent.services.expanded_reading import expanded_reading, ReadingPolicy
from evidence import gold, score
from statistics import mean


def run() -> None:
    choices = {
        f"scene{k}": ReadingPolicy("episode", k) for k in (15, 16, 17, 18, 19, 20)
    }
    choices["scene20_window"] = ReadingPolicy("episode", 20, 0, 18000)
    summary = {}
    for s in ("dev", "known", "val", "test"):
        records = {v: {} for v in choices}
        for item in read(ROOT / "inputs" / f"{s}.json"):
            n = item["id"]
            row = read(PREV / "retrieval/B0" / f"{n}.json")
            hits = [
                (i["chapter_id"], i["start"], i["end"])
                for i in row["ui"]
                if i["field"] == "text"
            ]
            for v, policy in choices.items():
                res = expanded_reading(
                    item["question"], row["observations"], book, summaries, hits, policy
                )
                if v == "scene20":
                    assert (
                        res["full"]
                        == read(ROOT / "selection/Scene20" / f"{n}.json")["full"]
                    )
                records[v][n] = dict(
                    chars=size(res["intervals"]),
                    full=res["full"],
                    extra=res["extra"],
                    intervals=res["intervals"],
                )
        labels = {n: g for n, g in gold(s).items() if not g["negative"]}
        for v in choices:
            vals = {n: score(g, records[v][n]["intervals"]) for n, g in labels.items()}
            summary.setdefault(v, {})[s] = dict(
                complete=sum(i["ok"] for i in vals.values()),
                found=sum(i["yes"] for i in vals.values()),
                mean_chars=round(mean(records[v][n]["chars"] for n in vals)),
                missing=[n for n, i in vals.items() if not i["ok"]],
                judgments=vals,
            )
        dump(ROOT / "checks" / f"sensitivity_{s}.json", records)
    dump(ROOT / "metrics/sensitivity.json", summary)
    for k, j in summary.items():
        print(k, [(i["complete"], i["found"], i["mean_chars"]) for i in j.values()])


if __name__ == "__main__":
    run()
