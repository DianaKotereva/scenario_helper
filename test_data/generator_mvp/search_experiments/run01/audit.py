import hashlib
import statistics

from profiles import BUDGET, ROOT, SNAP, dump, read


def main() -> None:
    calls = {}
    for path in sorted((ROOT / "calls").iterdir()):
        rows = [read(p) for p in path.glob("*/call.json")]
        for p in path.glob("*/call.json"):
            j = read(p)
            assert (
                j["request_sha256"]
                == hashlib.sha256((p.parent / "request.json").read_bytes()).hexdigest()
            )
            if j["status"] == "received":
                assert (p.parent / "raw.txt").is_file()
        calls[path.name] = dict(
            n=len(rows),
            errors=[
                p.parent.name
                for p in path.glob("*/call.json")
                if read(p)["status"] != "received"
            ],
            input=sum(i.get("usage", {}).get("prompt_tokens", 0) for i in rows),
            output=sum(i.get("usage", {}).get("completion_tokens", 0) for i in rows),
            med_s=statistics.median(i["seconds"] for i in rows),
        )
    emb = [read(p) for p in (ROOT / "embeddings").glob("batch*.json")]
    tokens = sum(i["usage"]["total_tokens"] for i in emb)
    costs = dict(
        **BUDGET.totals(),
        embeddings_tokens=tokens,
        proxy_reserve=sum(i["reserve"] for i in emb),
    )
    meta = dict(
        base="d2cd493",
        code=["906adf4", "d2bcae2", "13bd5fd"],
        snapshot=str(SNAP),
        series=calls,
        costs=costs,
        model="deepseek-flash",
        temperature=0,
        thinking="disabled",
        max_output=3000,
        setup=read(ROOT / "checks/checker/summary.json"),
        estimate=read(ROOT / "estimate.json"),
        K=read(ROOT / "freeze_K.json"),
        finalist=read(ROOT / "freeze_final.json"),
    )
    meta["sha256"] = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for pat in [
            "*.py",
            "inputs/*.json",
            "evaluation/*.json",
            "metrics/*.json",
            "grades/*/*.json",
            "keys/*.json",
        ]
        for p in ROOT.glob(pat)
    }
    for s in ["val", "test"]:
        if not (ROOT / "keys" / f"{s}.json").exists():
            continue
        mapping = read(ROOT / "keys" / f"{s}.json")
        assert len(mapping) == 144
        for code, series in mapping.items():
            n = code.split("-")[0]
            m = series.rsplit("_", 1)[0][4:]
            parsed = read(ROOT / "shown" / series / f"{n}.json")
            req = read(ROOT / "calls" / series / n / "request.json")
            msg = read(ROOT / "messages" / m / f"{n}.json")
            assert [i["content"] for i in req["messages"]] == [
                msg["system"],
                msg["user"],
            ]
            assert parsed["ui"] == read(ROOT / "retrieval/B0" / f"{n}.json")["ui"]
            assert (
                parsed["answer"]
                == read(ROOT / "blind" / s / f"{n}.json")["answers"][code]["answer"]
            )
    print(costs, [(v, x["errors"]) for v, x in calls.items() if x["errors"]])
    dump(ROOT / "manifest.json", meta)


if __name__ == "__main__":
    main()
