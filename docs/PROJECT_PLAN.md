# ANOMLUME — Project Plan (working name was OpsLens)

Local AI log-intelligence & incident-investigation desktop app. Model-first.

## Name
ANOMLUME is the public name. "OpsLens" collides with an existing ASE 2026 RCA repo (LLM agents) — do not publish under that name or claim it.

## Pipeline
Log file -> masking -> Drain3 -> event IDs -> block sequences -> PyTorch LSTM next-event predictor
-> score S_t = -log P(e_t | e_{t-k..t-1}) -> block score (mean + upper percentile) -> threshold calibrated on held-out NORMAL validation (e.g. p99)
-> incidents -> hybrid retrieval (BM25 + FAISS + RRF) -> optional local LLM (Ollama/llama.cpp) explains evidence.
Rules: LLM never decides anomaly; detection works with no Ollama; LLM never executes commands; no paid API.

## Positioning (honest)
Not a new algorithm. Independent, reproducible DeepLog-style LSTM + calibrated scoring + FP analysis + cited local RAG + desktop workflow.
Competitors: Loglizer, deep-loglizer, Drain3 (dependency), ADF, AI-Ops, OpenObserve, OpenRCA (too heavy). Never claim "better than" without experiments.
Isolation Forest beating the LSTM is a valid finding if reported honestly.

## Data
Primary: HDFS v1 (LogHub): 11.17M lines, 1.47 GiB, 575,061 blocks, 2.93% anomalous (16,838). Group by block_id.
Secondary: OpenStack (optional), BGL (stretch), Hadoop (optional).
Datasets stay OUTSIDE git; download script + attribution only (LogHub = research/academic use, cite papers).

## Model (starting hyperparams)
Embedding 64 -> LSTM 1x128 -> dropout 0.2 -> FC to vocab. CE loss, Adam, normal sequences only.

## Experiments
window 5/10/20; hidden 64/128; 1 vs 2 layers; score aggregation; thresholds; ordered vs shuffled; LSTM vs Isolation Forest (event-count features) = the key one.

## Metrics
Detector: precision, recall, F1, PR-AUC, ROC-AUC, FPR, top-k acc. RAG/LLM: Recall@5, MRR@10, citation correctness, faithfulness, abstention (40-60 hand-made questions). Perf: CPU latency, preprocessing time, peak RAM, throughput, model size.

## Acceptance
1 reproducible training/scores 2 comparable to baseline 3 threshold chosen without test data 4 FP/FN inspectable 5 source-linked retrieval 6 LLM cannot invent citations 7 runs locally, no paid API.

## Out of scope
Multi-agent, auto-remediation, full OpenRCA, metrics/tracing correlation, LLM fine-tuning. Live tail = stretch.

## Stack
Python, PyTorch, Drain3, pandas/NumPy/SQLite, scikit-learn, sentence-transformers, FAISS, rank-bm25, FastAPI, MLflow, pytest; Electron + React + TS.
