"""Ablation: ordered vs shuffled training (the direct 'does order matter' test).

Train the frozen config (h64_l2) on fit-eligible sequences whose token order is SHUFFLED, then score
ordered VAL. If the LSTM's value is order, the shuffled model should lose level-L1 (same-counts,
new-order) detection while keeping L2/L3 (count/novelty). Compares against the ordered s42 checkpoint.
VAL only; nothing touches test or the registry test slot.

Usage: PYTHONPATH=. uv run python scripts/ablation_shuffle.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from backend.evaluation import metrics as M
from backend.evaluation.benchmark import per_level_metrics
from backend.evaluation.levels import NoveltyLeveler
from backend.evaluation.threshold import threshold_for_fpr
from backend.models.detector import fast_block_scores
from backend.models.lstm import SeqLM
from backend.models.train import TrainConfig, train_model

FPRS = [0.001, 0.005, 0.01]


def dedup(seqs):
    c = Counter(seqs)
    return [list(k) for k in c], [float(v) for v in c.values()]


def load_ordered(run_id, vs):
    import torch

    ck = torch.load(f"artifacts/runs/{run_id}/model.pt", weights_only=False)
    c = ck["config"]
    m = SeqLM(vs, c["emb"], c["hidden"], c["layers"], c["dropout"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def report(tag, model, val_seqs, val_y, vn_seqs, vs, levels):
    vn = fast_block_scores(model, vn_seqs, vs)["max"]
    ev = fast_block_scores(model, val_seqs, vs)["max"]
    r = M.ranking_metrics(val_y, ev)
    print(f"\n[{tag}] PR-AUC={r['pr_auc']:.4f} ROC={r['roc_auc']:.4f}")
    for t in FPRS:
        tau, _ = threshold_for_fpr(vn, t)
        pred = (ev >= tau).astype(int)
        bm = M.binary_metrics(val_y, pred)
        lv = per_level_metrics(val_y, pred, levels)
        l1 = lv.get(1, {}).get("recall_anom")
        l2 = lv.get(2, {}).get("recall_anom")
        l3 = lv.get(3, {}).get("recall_anom")
        print(
            f"   FPR<={t:.3%}: fpr={bm['fpr']:.4%} recall={bm['recall']:.4f} F1={bm['f1']:.4f} "
            f"L1={l1 if l1 is None else round(l1, 3)} L2={l2 if l2 is None else round(l2, 3)} "
            f"L3={l3 if l3 is None else round(l3, 3)}"
        )
    return r["pr_auc"]


def main() -> int:
    vocab = json.loads(Path("datasets/processed/vocab.json").read_text())
    vs = vocab["size"]
    t = pq.read_table(
        "datasets/processed/sequences.parquet",
        columns=["label", "split", "fit_eligible", "event_ids", "token_ids"],
    )
    label = t.column("label").to_numpy()
    split = np.array(t.column("split").to_pylist())
    fit = t.column("fit_eligible").to_numpy()
    event = [tuple(x) for x in t.column("event_ids").to_pylist()]
    token = [tuple(x) for x in t.column("token_ids").to_pylist()]

    fit_ids = np.flatnonzero(fit)
    leveler = NoveltyLeveler([event[i] for i in fit_ids])
    vidx = np.flatnonzero(split == "val")
    val_token = [token[i] for i in vidx]
    val_y = label[vidx]
    val_levels = np.array(leveler.levels([event[i] for i in vidx]))
    vn_ids = vidx[val_y == 0]
    vn_token = [token[i] for i in vn_ids]

    # shuffled training sequences (seeded per-sequence permutation)
    rng = np.random.default_rng(42)
    fit_tokens = [token[i] for i in fit_ids]
    shuf = [tuple(np.array(s)[rng.permutation(len(s))].tolist()) for s in fit_tokens]
    tr_seqs, tr_w = dedup(shuf)
    vn_tr_seqs, vn_tr_w = dedup(
        [
            tuple(
                np.array(vn_token[i])[
                    np.random.default_rng(1).permutation(len(vn_token[i]))
                ].tolist()
            )
            for i in range(len(vn_token))
        ]
    )

    cfg = TrainConfig(vocab_size=vs, hidden=64, layers=2, seed=42, max_epochs=40, patience=5)
    model_shuf, hist = train_model(tr_seqs, tr_w, vn_tr_seqs, vn_tr_w, cfg)
    print(f"shuffled model trained {hist.best_epoch + 1}ep {hist.seconds:.0f}s")

    ordered = load_ordered("lstm_h64_l2_s42", vs)
    pr_ord = report("ORDERED (s42)", ordered, val_token, val_y, vn_token, vs, val_levels)
    pr_shuf = report("SHUFFLED", model_shuf, val_token, val_y, vn_token, vs, val_levels)
    print(
        f"\n=== ordered PR-AUC {pr_ord:.4f} vs shuffled {pr_shuf:.4f} "
        f"(delta {pr_ord - pr_shuf:+.4f}); watch the L1 rows ==="
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
