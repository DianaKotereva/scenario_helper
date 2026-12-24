import json
from pathlib import Path

import numpy as np
from opensearchpy import OpenSearch, helpers

d = Path("test_data/mvp_quick_fixes/run01")

base = Path("processed_data/final_snapshot_fullbook_verify_20260502")


def load(k: str) -> list:
    return [
        json.loads(l)
        for l in (base / (k + ".jsonl")).read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]


c = OpenSearch(hosts=["127.0.0.1:19235"], timeout=60)
assert c.info()["cluster_name"] == "generator-p0-01"
chap = load("chapters")
chunks = load("chunks")
idx = "mvp01chapters"
if not c.indices.exists(index=idx):
    c.indices.create(index=idx, body={"settings": {"number_of_replicas": 0}})
    helpers.bulk(
        c,
        (
            {
                "_index": idx,
                "_id": str(t["chapter_id"]),
                "_source": {"chapter_text": t["text"], "source_id": t["source_id"]},
            }
            for t in chap
        ),
        refresh=True,
    )
assert all(
    c.get(index=idx, id=t["chapter_id"])["_source"]["chapter_text"] == t["text"]
    for t in chap
)
print("Verified", len(chap), "chapters", flush=True)
texts = [t["text"] for t in chunks]
idx = "mvp01"
if not c.indices.exists(index=idx):
    c.indices.create(
        index=idx,
        body={
            "settings": {"index.knn": True, "number_of_replicas": 0},
            "mappings": {
                "properties": {
                    "vector_field": {
                        "type": "knn_vector",
                        "dimension": 1536,
                        "method": {
                            "name": "hnsw",
                            "engine": "faiss",
                            "space_type": "l2",
                        },
                    },
                    "text": {"type": "text"},
                    "metadata": {"type": "object"},
                }
            },
        },
    )
for i in range(0, len(texts), 96):
    f = d / f"emb{i}.npy"
    assert f.exists()
    helpers.bulk(
        c,
        (
            {
                "_index": idx,
                "_id": str(i + j),
                "_source": {
                    "text": texts[i + j],
                    "metadata": {
                        "source": "book",
                        "chapter_id": chunks[i + j]["chapter_id"],
                        "source_id": chunks[i + j]["source_id"],
                    },
                    "vector_field": v.tolist(),
                },
            }
            for j, v in enumerate(np.load(f))
        ),
    )
c.indices.refresh(index=idx)
assert c.count(index=idx)["count"] == len(texts)
print("Verified", len(texts), "vectors")
