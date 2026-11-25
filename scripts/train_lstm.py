"""Single-config LSTM training + VAL-only scoring sanity run (no test data touched).

Confirms the end-to-end pipeline before the full grid (step 2.5). Trains the full-prefix model on
fit-eligible deduplicated sequences, early-stops on val-normal NLL, then reports val PR-AUC/ROC-AUC
for each block-score aggregation.
Usage: PYTHONPATH=. uv run python scripts/train_lstm.py [--hidden 128] [--epochs 20]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from backend.evaluation import metrics as M
from backend.models.detector import block_score, sequence_scores
from backend.models.train import TrainConfig, train_model

AGGS = ["max", "mean", "sum", "mean_top3", "miss_top1", "miss_top3"]


def dedup(seqs):
    c = Counter(seqs)
    items = list(c.items())
    return [list(k) for k, _ in items], [float(v) for _, v in items]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=3)
    args = ap.parse_args()

    vocab = json.loads(Path("datasets/processed/vocab.json").read_text())
    vocab_size = vocab["size"]
    t = pq.read_table(
        "datasets/processed/sequences.parquet",
        columns=["label", "split", "fit_eligible", "token_ids"],
    )
    label = t.column("label").to_numpy()
    split = np.array(t.column("split").to_pylist())
    fit = t.column("fit_eligible").to_numpy()
    toks = [tuple(x) for x in t.column("token_ids").to_pylist()]

    train_seqs, train_w = dedup([toks[i] for i in np.flatnonzero(fit)])
    vn_mask = (split == "val") & (label == 0)
    val_norm_seqs, val_norm_w = dedup([toks[i] for i in np.flatnonzero(vn_mask)])
    val_idx = np.flatnonzero(split == "val")
    val_seqs = [toks[i] for i in val_idx]
    val_y = label[val_idx]

    print(
        f"train unique {len(train_seqs):,} (from {int(fit.sum()):,}); "
        f"val-normal unique {len(val_norm_seqs):,}; val blocks {len(val_seqs):,}"
    )

    cfg = TrainConfig(
        vocab_size=vocab_size,
        hidden=args.hidden,
        layers=args.layers,
        max_epochs=args.epochs,
        patience=args.patience,
        seed=42,
    )
    model, hist = train_model(train_seqs, train_w, val_norm_seqs, val_norm_w, cfg)
    print(
        f"trained {hist.best_epoch + 1} epochs (best val NLL {hist.best_val_nll:.4f}) "
        f"in {hist.seconds:.1f}s"
    )

    scores = sequence_scores(model, val_seqs, vocab_size)
    print("\nval ranking by aggregation:")
    for agg in AGGS:
        bs = np.array(block_score(scores, agg))
        r = M.ranking_metrics(val_y, bs)
        print(f"  {agg:10s} PR-AUC={r['pr_auc']:.4f}  ROC-AUC={r['roc_auc']:.4f}")
    print("\nbar to beat: 2-gram LM val PR-AUC ~0.77 (see BENCHMARKS); multiset lookup F1 0.99")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
