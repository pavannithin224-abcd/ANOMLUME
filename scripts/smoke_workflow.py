"""Real file->incidents workflow smoke through RealServices (ingest -> analyze -> incidents)."""

from __future__ import annotations

from backend.api.services import RealServices

MINI = "/tmp/mini_hdfs.log"

svc = RealServices(enable_llm=False)  # workflow doesn't need the LLM
print("ingesting", MINI)
job = svc.ingest(MINI)
print("JOB:", job)
jid = job["job_id"]
res = svc.analyze(jid)
print("ANALYZE:", res)
inc = svc.list_incidents(jid)
print(f"INCIDENTS: {len(inc)} (showing up to 5)")
for i in inc[:5]:
    print(f"  block={i['block_id']} score={i['score']:.2f} n_events={i['n_events']}")
if inc:
    d = svc.get_incident(jid, inc[0]["block_id"])
    print(f"DETAIL block={d['block_id']} events={d['n_events']} first_nll={d['per_event'][0]['nll']:.2f}")
