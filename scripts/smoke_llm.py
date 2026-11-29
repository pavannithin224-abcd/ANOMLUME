"""Real end-to-end LLM smoke test: GGUF model -> evidence -> verified, cited answer."""

from __future__ import annotations

from backend.llm.evidence import EvidenceBundle, Passage
from backend.llm.investigation import LlamaCppClient, investigate

MODEL = "artifacts/models/qwen2.5-1.5b-q4km.gguf"

bundle = EvidenceBundle(
    incident="Block blk_-5247 shows an unexpected 'writeBlock received exception' in its event "
    "sequence, followed by re-replication activity.",
    passages=[
        Passage(
            "c1", "hdfs_datanode", "writeBlock received exception",
            "A log line containing \"writeBlock ... received exception\" on a DataNode usually means "
            "the connection to the downstream (mirror) DataNode in the write pipeline was lost, or "
            "the mirror DataNode failed while receiving the block.",
        ),
        Passage(
            "c2", "hdfs_replication", "Under-replicated blocks and re-replication",
            "Re-replication may be triggered when a DataNode becomes unavailable. When a DataNode "
            "stops sending heartbeats, the NameNode marks it dead and schedules replication of the "
            "blocks it held onto other DataNodes.",
        ),
    ],
)

print("loading model (CPU)...")
client = LlamaCppClient(MODEL, n_threads=4)
print("investigating...")
v = investigate(bundle, client)
print(f"\nabstained={v.abstained}  rejected_citations={v.rejected_citations}")
for i, c in enumerate(v.claims, 1):
    mark = "OK " if c.supported else "DROP"
    print(f"[{mark}] claim {i}: {c.text}")
    for cit in c.valid_citations:
        print(f"        cite {cit.chunk_id}: \"{cit.quote[:70]}...\"")
