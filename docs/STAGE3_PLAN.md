# Stage 3 Plan — RAG + evidence-grounded LLM investigation (DRAFT for Pavan's review)

Status: PLAN ONLY. Nothing built. Detection already works without any of this (hard rule).

## Goal
Turn a detected incident (a flagged block + its per-event LSTM evidence) into an evidence-grounded
explanation: retrieve relevant troubleshooting documentation, and (optionally) have a local LLM
explain the likely cause — with every claim tied to a cited passage, and explicit abstention when
support is insufficient. The LLM NEVER decides anomalies and NEVER runs commands.

## Why this is the right next step
Stage 2 proved the detector learns order but HDFS barely rewards it. RAG is where ANOMLUME's
differentiators D2 (evidence lineage) and the citation/abstention discipline live — defensible,
measurable engineering that does not depend on beating a count lookup.

## Components (stack already frozen in DECISIONS.md)
1. **Corpus**: freely redistributable HDFS/Hadoop troubleshooting material (Apache Hadoop docs,
   HDFS architecture/ops guides, common-exception explanations). Chunk with metadata: doc id,
   source path/URL, section, char offsets. Kept out of git if license unclear; attribution kept.
2. **Keyword retrieval**: SQLite FTS5 `bm25()` (no new dependency).
3. **Semantic retrieval**: Sentence-Transformers compact model (candidate: `bge-small-en` ~130MB or
   `all-MiniLM-L6-v2` ~90MB) + `faiss-cpu`. DOWNLOAD needed (~90-130MB) — needs Pavan's OK.
4. **Fusion**: Reciprocal Rank Fusion of BM25 + FAISS. Optional cross-encoder rerank OFF by default.
5. **LLM (optional)**: Ollama 3B-class quantized (candidate `qwen2.5:3b` / `llama3.2:3b`, ~2GB).
   DOWNLOAD + install needs Pavan's OK. Detection and retrieval must run with Ollama absent.
6. **Evidence lineage + citation verifier**: raw line (file+line+ts) → template/event id → LSTM
   evidence (probs, NLL) → doc passage (id + exact quote) → claim. A DETERMINISTIC verifier rejects
   any citation whose chunk id is not in the retrieved set or whose quoted text is not a substring
   of that chunk. Insufficient support → abstain ("cannot establish the cause").

## Evaluation (built test-first, like Stage 2)
- Hand-build 40–60 incident questions with expected evidence + relevant doc references.
- Retriever: Recall@5, MRR@10 (BM25 vs FAISS vs RRF vs +rerank).
- LLM: citation correctness, faithfulness (claims grounded in retrieved text), abstention rate on
  unanswerable questions. Evaluate retriever and LLM separately.
- Determinism where possible; LLM calls pinned (temperature 0, fixed model digest) and logged.

## Build order and gates
1. Corpus assembly + chunking + metadata (no model). Gate: show corpus sources + license notes.
2. BM25 (FTS5) + FAISS + RRF retrieval, test-first. **DOWNLOAD gate**: embedding model (~90-130MB).
3. Retrieval eval on the 40–60 questions. Gate: show Recall@5/MRR before adding the LLM.
4. Evidence lineage + deterministic citation verifier (no LLM needed; fully testable).
5. LLM investigation layer. **DOWNLOAD gate**: Ollama + 3B model (~2GB). Prompt = evidence-
   constrained; output structured with per-claim citations; verifier enforces; abstention path.
6. LLM eval (citation correctness, faithfulness, abstention). Gate: show results.

## Risks / rules
- Two downloads (embedding model ~130MB, Ollama+model ~2GB) — both need Pavan's explicit OK; he
  dislikes unrequested large downloads. Everything else is already installed.
- Corpus licensing: use only redistributable docs; keep attribution; corpus out of git if unclear.
- RAM: never run the LLM during model training; load heavy components lazily.
- No paid APIs, no cloud. Local-first.
- Honesty: report retriever and LLM metrics separately; abstention is a feature, not a failure.

## Decisions needed from Pavan
1. Approve this plan (or adjust).
2. Corpus scope: Apache Hadoop/HDFS official docs only, or add community troubleshooting write-ups?
3. OK to download the embedding model (~130MB) at step 2, and Ollama + a 3B model (~2GB) at step 5?
4. Sequencing: do Phase 3 RAG next, OR first add a 2nd dataset (OpenStack/BGL) to strengthen the
   detector story? (Alpha's lean: a 2nd dataset is the smaller, higher-signal win for the ML
   narrative; RAG is the bigger build and the stronger portfolio differentiator. Either is valid.)
