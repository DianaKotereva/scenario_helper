"""Paired question-level comparisons over blinded Codex ratings."""

from evidence import ROOT, gold
from profiles import read, dump
from pairs import paired
import sys
import time


def unblind(tag: str) -> dict:
    mapping = read(ROOT / "keys" / f"{tag}.json")
    rows = {}
    for path in (ROOT / "grades" / tag).glob("*.json"):
        chunk = read(path)
        assert not rows.keys() & chunk.keys()
        rows.update(chunk)
    missing = mapping.keys() - rows.keys()
    if missing:
        raise ValueError(f"{tag}: {len(missing)} missing")
    out = {}
    for k, j in rows.items():
        name = mapping[k]
        v = name.split("_")[0]
        n = k.rsplit("-", 1)[0]
        assert (
            isinstance(j["full"], bool)
            and isinstance(j["verified"], bool)
            and isinstance(j["critical"], bool)
        )
        assert not j["verified"] or j["full"]
        out.setdefault(v, {}).setdefault(n, []).append(dict(j, blind_id=k, series=name))
    return out


def report(split: str, rep: bool = False) -> dict:
    labels = gold(split.removesuffix("_compact"))
    rows = unblind(split)
    tag = split
    if rep:
        tag += "_rep"
        repeated = unblind(tag)
        rows = {
            v: {n: rows[v][n] + cases for n, cases in tab.items()}
            for v, tab in repeated.items()
        }
    out = {}
    for v, groups in rows.items():
        assert set(labels) == set(groups)
        decisions = {}
        tokens = 0
        for n, answers in groups.items():
            assert len(answers) == (3 if rep else 1)
            g = labels[n]
            for a in answers:
                assert (
                    set(a["hit"]) <= set(range(len(g["required"]))) or g["negative"]
                ), (n, a["hit"])
                tokens += (
                    read(ROOT / "calls" / a["series"] / n / "call.json")
                    .get("usage", {})
                    .get("prompt_tokens", 0)
                )
            decisions[n] = dict(
                **{
                    metric: sum(int(a[metric]) for a in answers)
                    for metric in ("full", "verified", "critical")
                },
                hit=sum(len(a["hit"]) for a in answers),
                answers=answers,
            )
        summary = {
            metric: sum(
                j[metric] for n, j in decisions.items() if not labels[n]["negative"]
            )
            for metric in ("full", "verified", "critical", "hit")
        }
        summary.update(
            negative=sum(
                j["full"] for n, j in decisions.items() if labels[n]["negative"]
            ),
            tokens=tokens,
        )
        out[v] = dict(summary=summary, rows=decisions)
        print(tag, v, *summary.values())
    comparisons = {}
    for v in rows:
        for w in rows:
            if v == w:
                continue
            table = {}
            for metric in ("full", "verified", "critical", "hit"):
                values = {
                    n: (out[v]["rows"][n][metric] - out[w]["rows"][n][metric])
                    / len(rows[v][n])
                    for n, g in labels.items()
                    if not g["negative"]
                }
                table[metric] = paired(values, labels)
            comparisons[v + " vs " + w] = table
    dump(ROOT / "metrics" / f"{tag}_answers.json", out)
    dump(ROOT / "metrics" / f"{tag}_answer_pairs.json", comparisons)
    return out


def freeze() -> None:
    ranking = report("dev")

    def key(v: str) -> tuple:
        j = ranking[v]["summary"]
        return j["full"], j["verified"], -j["critical"], -j["tokens"]

    v = max((v for v in ranking if v != "B0"), key=key)
    path = ROOT / "candidate.json"
    if path.exists():
        assert read(path)["arm"] == v
    else:
        dump(
            path,
            dict(
                time=time.time(),
                arm=v,
                sort=key(v),
                criteria=read(ROOT / "plan.json")["updated"]["scope"],
            ),
        )
    print("Candidate", v)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        if s == "freeze":
            freeze()
        else:
            report(s.removesuffix("_rep"), s.endswith("_rep"))
