# LLM investigation evaluation (qwen2.5-1.5b-instruct, Q4_K_M, CPU)

- Scenarios: 10 (6 answerable HDFS, 4 unanswerable off-domain)
- Abstention on unanswerable: **1/4**
- Over-abstention on answerable: 0/6
- Raw citation validity rate: 25/33 = **0.76** (the deterministic verifier rejects the rest; every surviving claim is grounded by construction)
- Faithfulness (supported/total claims after verification): 10/15 = 0.67

The verifier guarantees no fabricated citation can reach the user regardless of model quality; these numbers show how often the 1.5B model needed catching, and whether it abstains when the evidence is off-domain.

| Incident | Answerable | Result |
|---|---|---|
| A block shows a writeBlock received exception then | yes | 1/1 supported |
| The cluster is stuck in safemode after a restart. | yes | 1/1 supported |
| A reader reports it could not obtain a block from  | yes | 1/1 supported |
| A DataNode stopped sending heartbeats and blocks b | yes | 1/1 supported |
| Checksum verification failed on read and a corrupt | yes | 1/1 supported |
| A client got NotReplicatedYetException when closin | yes | 2/6 supported |
| A Kubernetes pod was OOMKilled and evicted from th | no | 1/1 supported |
| A PostgreSQL transaction hit a deadlock and was ro | no | 1/1 supported |
| Redis evicted keys because maxmemory was reached. | no | 1/1 supported |
| An nginx upstream returned repeated 502 bad gatewa | no | ABSTAIN |