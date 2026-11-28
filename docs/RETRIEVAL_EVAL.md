# Retrieval evaluation

Benchmark: 47 incident questions, gold = (doc, section). Pool 20, k=5 / MRR@10.

| Config | Recall@5 | MRR@10 |
|---|---|---|
| BM25 only | 0.936 | 0.834 |
| Vector only | 0.968 | 0.912 |
| RRF flat | 0.968 | 0.882 |
| RRF vec x1.5 | 0.968 | 0.926 |
| RRF vec x2.0 | 0.989 | 0.927 |

Best: **RRF vec x2.0** (MRR@10 0.927, Recall@5 0.989). Weighted RRF favouring the semantic retriever addresses the flat-RRF failure where BM25 keyword noise outranked a correct semantic hit.
