import statistics
import sys

from profiles import ROOT, dump, read


def score(g: dict, spans: list) -> dict:
    def one(j: dict) -> int:
        cid, a, b = j["chapter_id"], j["start"], j["end"]
        return max(
            [0]
            + [
                int(x <= a and b <= y) + 1
                for c, x, y in spans
                if cid == c and a < y and b > x
            ]
        )

    points = []
    for i in range(len(g["required"])):
        if "evidence_sets" in g:
            sets = [[g["spans"][k] for k in group] for group in g["evidence_sets"][i]]
        else:
            sets = [[j for j in g["spans"] if i in j["facts"]]]
        sets.extend(j["spans"] for j in g.get("alternatives", []) if j["fact"] == i)
        result = [list(map(one, group)) for group in sets if group]
        status = (
            2
            if any(min(group) == 2 for group in result)
            else int(any(max(group) for group in result))
        )
        points.append(status)
    return dict(
        details=points,
        yes=points.count(2),
        count=len(points),
        ok=min(points) == 2,
        anchors=[one(j) for j in g["spans"]],
    )


def table(s: str) -> None:
    golden = read(ROOT / "evaluation" / f"{s}.json")
    gold = {g["id"]: g for g in golden if g["id"] != "UN" and not g.get("negative")}
    supp = ROOT / "evaluation" / f"{s}_supplement.json"
    if supp.exists():
        for item in read(supp):
            gold[item["id"]].setdefault("alternatives", []).append(item)
    results = {}
    for v in ["B0"] + sorted(
        p.name for p in (ROOT / "selection").iterdir() if p.name != "B0"
    ):
        if not all((ROOT / "selection" / v / f"{n}.json").exists() for n in gold):
            continue
        ratings = {}
        for n, g in gold.items():
            row = read(ROOT / "selection" / v / f"{n}.json")
            ratings[n] = dict(
                **score(g, row["intervals"]),
                chars=row["chars"],
                diff=row["chars"] - row["cap"],
            )
        full = [n for n in gold if ratings[n]["ok"]]
        found = [
            f"{n}:{i}"
            for n in gold
            for i, x in enumerate(ratings[n]["details"])
            if x == 2
        ]
        was = results.get("B0", {}).get("found", found)
        up = [i for i in found if i not in was]
        down = [i for i in was if i not in found]
        mean = statistics.mean(j["yes"] / j["count"] for j in ratings.values())
        diff = round(statistics.mean(j["diff"] for j in ratings.values()))
        results[v] = dict(
            full=full,
            found=found,
            up=up,
            down=down,
            mean=mean,
            diff=diff,
            ratings=ratings,
        )
        print(
            v,
            len(full),
            len(found),
            round(mean, 3),
            diff,
            "+",
            ",".join(up),
            "-",
            ",".join(down),
        )
    dump(ROOT / "metrics" / f"{s}.json", results)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        table(s)
