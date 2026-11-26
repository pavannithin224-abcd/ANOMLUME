"""Train the focused LSTM grid, VAL-only, logging each run to the registry. Test is never touched.

Primary grid: full-prefix LM, hidden {64,128} x layers {1,2} x seeds {42,43,44} = 12 runs.
Each run: train with early stopping on val-normal NLL, score val with the fast vectorized scorer,
record val PR-AUC/ROC-AUC for every block-score aggregation, save a checkpoint. Summary written to
docs/GRID_RESULTS.md. Selection (val only): best val PR-AUC over all blocks, ties -> fewer params.

Usage: PYTHONPATH=. uv run python scripts/run_grid.py [--smoke]
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from backend.evaluation import metrics as M
from backend.evaluation.registry import Registry
from backend.models.detector import fast_block_scores
from backend.models.train import TrainConfig, train_model

AGGS = ["max", "mean", "sum", "mean_top3", "miss_top1", "miss_top3", "miss_top5"]
RUNS_DIR = Path("artifacts/runs")


def dedup(seqs):
    c = Counter(seqs)
    return [list(k) for k in c], [float(v) for v in c.values()]


def git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True
    ).stdout.strip()


def load():
    vocab = json.loads(Path("datasets/processed/vocab.json").read_text())
    manifest = json.loads(Path("datasets/processed/splits_manifest.json").read_text())
    t = pq.read_table(
        "datasets/processed/sequences.parquet",
        columns=["label", "split", "fit_eligible", "token_ids"],
    )
    label = t.column("label").to_numpy()
    split = np.array(t.column("split").to_pylist())
    fit = t.column("fit_eligible").to_numpy()
    toks = [tuple(x) for x in t.column("token_ids").to_pylist()]
    train_seqs, train_w = dedup([toks[i] for i in np.flatnonzero(fit)])
    vn = (split == "val") & (label == 0)
    vn_seqs, vn_w = dedup([toks[i] for i in np.flatnonzero(vn)])
    vidx = np.flatnonzero(split == "val")
    return {
        "vocab": vocab,
        "manifest": manifest,
        "train_seqs": train_seqs,
        "train_w": train_w,
        "vn_seqs": vn_seqs,
        "vn_w": vn_w,
        "val_seqs": [toks[i] for i in vidx],
        "val_y": label[vidx],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    args = ap.parse_args()

    d = load()
    vocab_size = d["vocab"]["size"]
    if args.smoke:
        grid = [(32, 1, 42)]
        args.epochs, args.patience = 2, 1
    else:
        grid = [(h, lay, s) for h in (64, 128) for lay in (1, 2) for s in (42, 43, 44)]

    reg = Registry("artifacts/experiments.sqlite")
    gc = git_commit()
    results = []
    for i, (hidden, layers, seed) in enumerate(grid, 1):
        rid = f"lstm_h{hidden}_l{layers}_s{seed}"
        cfg = TrainConfig(
            vocab_size=vocab_size,
            hidden=hidden,
            layers=layers,
            seed=seed,
            max_epochs=args.epochs,
            patience=args.patience,
        )
        model, hist = train_model(d["train_seqs"], d["train_w"], d["vn_seqs"], d["vn_w"], cfg)
        scores = fast_block_scores(model, d["val_seqs"], vocab_size)
        aggm = {agg: M.ranking_metrics(d["val_y"], scores[agg]) for agg in AGGS}
        best_agg = max(
            AGGS, key=lambda a: aggm[a]["pr_auc"] if not np.isnan(aggm[a]["pr_auc"]) else -1
        )
        nparams = sum(p.numel() for p in model.parameters())
        row = {
            "run_id": rid,
            "hidden": hidden,
            "layers": layers,
            "seed": seed,
            "params": nparams,
            "epochs": hist.best_epoch + 1,
            "val_nll": hist.best_val_nll,
            "seconds": round(hist.seconds, 1),
            "best_agg": best_agg,
            "best_pr_auc": aggm[best_agg]["pr_auc"],
            "best_roc_auc": aggm[best_agg]["roc_auc"],
            "agg_pr_auc": {a: aggm[a]["pr_auc"] for a in AGGS},
        }
        results.append(row)
        reg.add_run(
            rid,
            kind="lstm",
            config={
                "hidden": hidden,
                "layers": layers,
                "full_prefix": True,
                "eos": True,
                "params": nparams,
            },
            seed=seed,
            split_digest=d["manifest"]["split_digest"],
            vocab_hash=str(vocab_size),
            git_commit=gc,
        )
        reg.set_val_metrics(rid, row)
        rd = RUNS_DIR / rid
        rd.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "config": cfg.__dict__}, rd / "model.pt")
        print(
            f"[{i}/{len(grid)}] {rid}: {row['epochs']}ep {row['seconds']}s "
            f"best_agg={best_agg} PR-AUC={row['best_pr_auc']:.4f} ROC={row['best_roc_auc']:.4f}",
            flush=True,
        )

    write_summary(results, d["manifest"])
    print("\nDONE. Summary -> docs/GRID_RESULTS.md")
    return 0


def write_summary(results, manifest) -> None:
    ranked = sorted(results, key=lambda r: (-r["best_pr_auc"], r["params"]))
    digest16 = manifest["split_digest"][:16]
    L = [
        "# LSTM Grid — val results (test untouched)",
        "",
        (
            f"Split digest {digest16}. Selection: best val PR-AUC (all blocks), tie-break fewer params. "
            "Baselines to beat: 2-gram LM PR-AUC 0.7691; multiset lookup F1 0.9895."
        ),
        "",
        "| run | hidden | layers | seed | params | epochs | val NLL | best agg | val PR-AUC | val ROC-AUC |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in ranked:
        L.append(
            f"| {r['run_id']} | {r['hidden']} | {r['layers']} | {r['seed']} | {r['params']:,} | "
            f"{r['epochs']} | {r['val_nll']:.4f} | {r['best_agg']} | {r['best_pr_auc']:.4f} | "
            f"{r['best_roc_auc']:.4f} |"
        )
    w = ranked[0]
    L += [
        "",
        (
            f"Selected (val): {w['run_id']} - best agg {w['best_agg']}, val PR-AUC "
            f"{w['best_pr_auc']:.4f}. Frozen for the single test evaluation at step 2.6."
        ),
        "",
    ]
    Path("docs/GRID_RESULTS.md").write_text("\n".join(L))


if __name__ == "__main__":
    raise SystemExit(main())
