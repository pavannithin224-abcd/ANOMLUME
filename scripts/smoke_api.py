"""Real end-to-end API smoke test: live app + RealServices over the actual model stack."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.api.services import RealServices

ROOT = Path(__file__).resolve().parents[1]
c = TestClient(create_app(RealServices()))

print("HEALTH:", c.get("/health").json())

print("\nRETRIEVE 'writeBlock exception mirror':")
for h in c.post("/retrieve", json={"query": "writeBlock exception mirror", "k": 2}).json()["hits"]:
    print(f"  [{h['score']:.3f}] {h['doc_id']} / {h['section']}")

# a real anomalous val block
t = pq.read_table(
    ROOT / "datasets/processed/sequences.parquet", columns=["label", "split", "token_ids"]
)
split = np.array(t.column("split").to_pylist())
label = t.column("label").to_numpy()
tok = t.column("token_ids").to_pylist()
anom = tok[int(np.flatnonzero((split == "val") & (label == 1))[0])]
d = c.post("/detect", json={"event_ids": list(anom), "block_id": "blk_demo"}).json()
print(
    f"\nDETECT anomalous block: score={d['score']:.3f} threshold={d['threshold']:.3f} anomaly={d['anomaly']} events={len(d['per_event'])}"
)

print("\nINVESTIGATE (on-domain):")
r = c.post(
    "/investigate",
    json={
        "incident": "A block shows a writeBlock received exception then re-replication.",
        "query": "writeBlock exception mirror pipeline",
    },
).json()
print(
    f"  abstained={r['abstained']} reason={r['reason']} rel={r['top_relevance']:.3f} rejected={r['rejected_citations']}"
)
for cl in r["claims"]:
    print(f"    [{'OK' if cl['supported'] else 'DROP'}] {cl['text'][:70]}")

print("\nINVESTIGATE (off-domain, expect abstain):")
r2 = c.post(
    "/investigate",
    json={
        "incident": "A Kubernetes pod was OOMKilled and evicted.",
        "query": "kubernetes pod eviction",
    },
).json()
print(f"  abstained={r2['abstained']} reason={r2['reason']} rel={r2['top_relevance']:.3f}")
