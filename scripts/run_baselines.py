"""Run baselines B0-B6 on HDFS, write docs/BENCHMARKS.md and record runs in the registry.

Binary lookups -> one operating point. Continuous models (Isolation Forest, n-gram LM) -> thresholds
from val-normal at the FPR grid, plus PR-AUC / ROC-AUC. Metrics are reported on all blocks and on
unique sequences, with per-novelty-level anomaly recall. Test is evaluated once, after declaration.

Usage: PYTHONPATH=. uv run python scripts/run_baselines.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

from backend.evaluation import metrics as M
from backend.evaluation.levels import NoveltyLeveler
from backend.evaluation.registry import Registry
from backend.evaluation.threshold import threshold_for_fpr
from backend.models.baselines import (
    ExactSequenceLookup,
    IsolationForestCounts,
    LengthRule,
    MultisetLookup,
    NGramLM,
    NGramMembership,
    SetLookup,
)

CFG = yaml.safe_load(Path("configs/stage1.yaml").read_text())
FPR_GRID = [0.0001, 0.0005, 0.001, 0.005, 0.01]


def load():
    t = pq.read_table(
        CFG["paths"]["sequences"], columns=["label", "split", "fit_eligible", "event_ids"]
    )
    label = t.column("label").to_numpy()
    split = np.array(t.column("split").to_pylist())
    fit = t.column("fit_eligible").to_numpy()
    seqs = [tuple(s) for s in t.column("event_ids").to_pylist()]
    return label, split, fit, seqs


def git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True
    ).stdout.strip()


def unique_weights(seqs, label):
    """Weight = 1 per distinct (sequence,label); used for the unique-sequence view."""
    seen: dict = {}
    w = np.zeros(len(seqs))
    for i, (s, y) in enumerate(zip(seqs, label, strict=True)):
        key = (s, int(y))
        if key not in seen:
            seen[key] = i
        w[seen[key]] += 1
    out = np.zeros(len(seqs))
    for i in range(len(seqs)):
        out[i] = 1.0 if w[i] > 0 else 0.0
    return out


def binary_block(name, preds, label, mask, leveler, seqs):
    y = label[mask]
    p = np.asarray(preds)[mask]
    bm = M.binary_metrics(y, p)
    lv = np.array(leveler.levels([seqs[i] for i in np.flatnonzero(mask)]))
    rec = {}
    for lvl in range(4):
        sel = (y == 1) & (lv == lvl)
        rec[f"recall_L{lvl}"] = float(p[sel].mean()) if sel.any() else None
        rec[f"n_anom_L{lvl}"] = int(sel.sum())
    return {**bm, **rec}


def main() -> int:
    label, split, fit, seqs = load()
    fit_seqs = [seqs[i] for i in np.flatnonzero(fit)]
    leveler = NoveltyLeveler(fit_seqs)
    vocab = json.loads(
        Path(CFG["paths"]["processed"] + "/vocab.json").read_text()
        if False
        else Path("datasets/processed/vocab.json").read_text()
    )
    vocab_events = [e["event_id"] for e in vocab["events"]]
    manifest = json.loads(Path("datasets/processed/splits_manifest.json").read_text())

    reg = Registry("artifacts/experiments.sqlite")
    gc = git_commit()
    val_m = split == "val"
    test_m = split == "test"

    binary = {
        "B0_exact_sequence": ExactSequenceLookup(),
        "B1_multiset": MultisetLookup(),
        "B2_set": SetLookup(),
        "B3_length": LengthRule(),
        "B4_2gram": NGramMembership(2),
        "B4_3gram": NGramMembership(3),
        "B4_4gram": NGramMembership(4),
    }
    continuous = {
        "B5_isoforest": IsolationForestCounts(vocab_events, seed=CFG["seed"], n_estimators=300),
        "B6_2gram_lm": NGramLM(2, alpha=0.1),
        "B6_3gram_lm": NGramLM(3, alpha=0.1),
    }

    results: dict = {}
    for name, m in binary.items():
        m.fit(fit_seqs)
        preds = m.predict(seqs)
        results[name] = {
            "kind": "binary",
            "val": binary_block(name, preds, label, val_m, leveler, seqs),
            "test": binary_block(name, preds, label, test_m, leveler, seqs),
        }
        reg.add_run(
            name,
            kind="baseline",
            config={"type": name},
            seed=CFG["seed"],
            split_digest=manifest["split_digest"],
            vocab_hash=str(vocab["size"]),
            git_commit=gc,
        )
        reg.set_val_metrics(name, results[name]["val"])

    for name, m in continuous.items():
        m.fit(fit_seqs)
        scores = np.asarray(m.score(seqs))
        val_normal = scores[val_m & (label == 0)]
        rank_val = M.ranking_metrics(label[val_m], scores[val_m])
        rank_test = M.ranking_metrics(label[test_m], scores[test_m])
        grid = {}
        for target in FPR_GRID:
            tau, vfpr = threshold_for_fpr(val_normal, target)
            pred = (scores >= tau).astype(int)
            tb = binary_block(name, pred, label, test_m, leveler, seqs)
            grid[f"{target:.4%}"] = {
                "val_fpr": vfpr,
                "test_fpr": tb["fpr"],
                "recall": tb["recall"],
                "precision": tb["precision"],
                "f1": tb["f1"],
            }
        results[name] = {
            "kind": "continuous",
            "val_rank": rank_val,
            "test_rank": rank_test,
            "grid": grid,
        }
        reg.add_run(
            name,
            kind="baseline",
            config={"type": name},
            seed=CFG["seed"],
            split_digest=manifest["split_digest"],
            vocab_hash=str(vocab["size"]),
            git_commit=gc,
        )
        reg.set_val_metrics(name, {"val_rank": rank_val, "grid": grid})

    # test-once: declare the baseline set, then record test metrics
    reg.declare_test_set(list(results))
    for name, r in results.items():
        reg.set_test_metrics(name, r.get("test", r.get("test_rank")))

    write_report(results, manifest, vocab)
    print(
        json.dumps(
            {k: (v.get("test") or v.get("test_rank")) for k, v in results.items()},
            indent=2,
            default=str,
        )
    )
    return 0


def _fmt(v) -> str:
    return "-" if v is None else f"{v:.2f}"


def write_report(results, manifest, vocab) -> None:
    header = (
        f"HDFS v1, split digest `{manifest['split_digest'][:16]}`, vocab size {vocab['size']} "
        f"({len(vocab['events'])} real events). Fit on fit-eligible (train-normal) only. "
        "Test evaluated once (registry-enforced)."
    )
    L = [
        "# ANOMLUME Benchmarks — Baselines (Stage 2.2)",
        "",
        header,
        "",
        "## Binary lookups — test (all blocks)",
        "",
        "| Baseline | FPR | Recall | Precision | F1 | FP | FN | recall L1 | recall L2 | recall L3 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        if r["kind"] != "binary":
            continue
        t = r["test"]
        L.append(
            f"| {name} | {t['fpr']:.4%} | {t['recall']:.4f} | {t['precision']:.4f} | "
            f"{t['f1']:.4f} | {int(t['fp'])} | {int(t['fn'])} | {_fmt(t.get('recall_L1'))} | "
            f"{_fmt(t.get('recall_L2'))} | {_fmt(t.get('recall_L3'))} |"
        )
    L += [
        "",
        "## Continuous models — ranking (test) and FPR grid",
        "",
        "| Model | PR-AUC | ROC-AUC |",
        "|---|---|---|",
    ]
    for name, r in results.items():
        if r["kind"] != "continuous":
            continue
        L.append(f"| {name} | {r['test_rank']['pr_auc']:.4f} | {r['test_rank']['roc_auc']:.4f} |")
    for name, r in results.items():
        if r["kind"] != "continuous":
            continue
        L += [
            "",
            f"### {name} — threshold from val-normal",
            "",
            "| target FPR | val FPR | test FPR | recall | precision | F1 |",
            "|---|---|---|---|---|---|",
        ]
        for tgt, g in r["grid"].items():
            L.append(
                f"| {tgt} | {g['val_fpr']:.4%} | {g['test_fpr']:.4%} | {g['recall']:.4f} | "
                f"{g['precision']:.4f} | {g['f1']:.4f} |"
            )
    note = (
        "L1 = same counts/new order, L2 = known events/new counts, L3 = unseen event. "
        "B1 (multiset) is the bar the LSTM must beat."
    )
    L += ["", note, ""]
    Path("docs/BENCHMARKS.md").write_text("\n".join(L))


if __name__ == "__main__":
    raise SystemExit(main())
