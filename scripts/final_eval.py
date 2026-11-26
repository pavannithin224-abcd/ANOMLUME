"""Single final evaluation of the frozen LSTM on TEST, vs baselines, with honest slices.

Safety: `--dry-run` evaluates on VAL (thresholds from val-normal) and writes NOTHING to the
registry test slot — used to validate the whole pipeline. Only `--test` runs the one real test
evaluation and records it once per frozen seed (registry enforces test-once).

Frozen model: config h64_l2 (3 seeds). Headline = median-val seed (s42); variance = mean±std
over the 3 seeds. Aggregation = max NLL (won every grid run).

Usage:
  PYTHONPATH=. uv run python scripts/final_eval.py --dry-run
  PYTHONPATH=. uv run python scripts/final_eval.py --test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from backend.evaluation import metrics as M
from backend.evaluation.benchmark import correctness_mcnemar, per_level_metrics, unique_weights
from backend.evaluation.levels import NoveltyLeveler
from backend.evaluation.registry import Registry
from backend.evaluation.threshold import threshold_for_fpr
from backend.models.baselines import MultisetLookup
from backend.models.detector import fast_block_scores
from backend.models.lstm import SeqLM

FROZEN = ["lstm_h64_l2_s42", "lstm_h64_l2_s43", "lstm_h64_l2_s44"]
HEADLINE = "lstm_h64_l2_s42"  # median val PR-AUC of the three
FPR_GRID = [0.0001, 0.0005, 0.001, 0.005, 0.01]


def load():
    vocab = json.loads(Path("datasets/processed/vocab.json").read_text())
    manifest = json.loads(Path("datasets/processed/splits_manifest.json").read_text())
    t = pq.read_table(
        "datasets/processed/sequences.parquet",
        columns=["label", "split", "fit_eligible", "event_ids", "token_ids"],
    )
    return {
        "vocab": vocab,
        "manifest": manifest,
        "label": t.column("label").to_numpy(),
        "split": np.array(t.column("split").to_pylist()),
        "fit": t.column("fit_eligible").to_numpy(),
        "event": [tuple(x) for x in t.column("event_ids").to_pylist()],
        "token": [tuple(x) for x in t.column("token_ids").to_pylist()],
    }


def load_model(run_id, vocab_size):
    ckpt = torch.load(f"artifacts/runs/{run_id}/model.pt", weights_only=False)
    c = ckpt["config"]
    m = SeqLM(vocab_size, c["emb"], c["hidden"], c["layers"], c["dropout"])
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m


def idx(d, split):
    return np.flatnonzero(d["split"] == split)


def sub(seq_list, ids):
    return [seq_list[i] for i in ids]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    if args.dry_run == args.test:
        raise SystemExit("choose exactly one of --dry-run / --test")
    eval_split = "val" if args.dry_run else "test"

    d = load()
    vs = d["vocab"]["size"]
    fit_ids = np.flatnonzero(d["fit"])
    fit_event = sub(d["event"], fit_ids)
    leveler = NoveltyLeveler(fit_event)

    # evaluation population
    ev = idx(d, eval_split)
    ev_label = d["label"][ev]
    ev_event = sub(d["event"], ev)
    ev_token = sub(d["token"], ev)
    ev_levels = np.array(leveler.levels(ev_event))
    uw = unique_weights(ev_event, ev_label)

    # val-normal token scores feed every threshold (never the eval set)
    vn_ids = idx(d, "val")[d["label"][idx(d, "val")] == 0]
    vn_token = sub(d["token"], vn_ids)

    # ---- baseline on the eval population (multiset lookup = the operating-point bar)
    ms = MultisetLookup().fit(fit_event)
    ms_pred = np.array(ms.predict(ev_event))

    print(
        f"=== FINAL EVAL ({eval_split}) ===  blocks={len(ev):,}  anomalies={int(ev_label.sum()):,}  "
        f"unique={int(uw.sum()):,}"
    )
    ms_m = M.binary_metrics(ev_label, ms_pred)
    print(
        f"multiset lookup: F1={ms_m['f1']:.4f} FPR={ms_m['fpr']:.4%} recall={ms_m['recall']:.4f} "
        f"FP={int(ms_m['fp'])} FN={int(ms_m['fn'])}"
    )

    reg = Registry("artifacts/experiments.sqlite")
    if args.test:
        reg.declare_test_set(FROZEN)

    per_seed = {}
    for rid in FROZEN:
        model = load_model(rid, vs)
        vn_scores = fast_block_scores(model, vn_token, vs)["max"]
        ev_scores = fast_block_scores(model, ev_token, vs)["max"]
        rank_all = M.ranking_metrics(ev_label, ev_scores)
        rank_uniq = M.ranking_metrics(ev_label, ev_scores, weight=uw)
        grid = []
        for tgt in FPR_GRID:
            tau, vfpr = threshold_for_fpr(vn_scores, tgt)
            pred = (ev_scores >= tau).astype(int)
            bm = M.binary_metrics(ev_label, pred)
            lv = per_level_metrics(ev_label, pred, ev_levels)
            grid.append(
                {
                    "target": tgt,
                    "val_fpr": vfpr,
                    "eval_fpr": bm["fpr"],
                    "recall": bm["recall"],
                    "precision": bm["precision"],
                    "f1": bm["f1"],
                    "recall_L1": lv.get(1, {}).get("recall_anom"),
                    "recall_L2": lv.get(2, {}).get("recall_anom"),
                    "recall_L3": lv.get(3, {}).get("recall_anom"),
                }
            )
        # headline operating point: match the multiset lookup's eval FPR as closely as possible
        tau_m, _vfpr_m = threshold_for_fpr(vn_scores, max(ms_m["fpr"], 1e-9))
        pred_m = (ev_scores >= tau_m).astype(int)
        mc_vs_ms = correctness_mcnemar(ev_label, pred_m, ms_pred)
        per_seed[rid] = {
            "rank_all": rank_all,
            "rank_uniq": rank_uniq,
            "grid": grid,
            "at_ms_fpr": {
                **M.binary_metrics(ev_label, pred_m),
                "mcnemar_vs_multiset": mc_vs_ms,
                "levels": per_level_metrics(ev_label, pred_m, ev_levels),
            },
        }
        print(
            f"\n[{rid}] PR-AUC all={rank_all['pr_auc']:.4f} uniq={rank_uniq['pr_auc']:.4f} "
            f"ROC={rank_all['roc_auc']:.4f}"
        )
        for g in grid:
            print(
                f"   FPR<= {g['target']:.4%}: eval_fpr={g['eval_fpr']:.4%} recall={g['recall']:.4f} "
                f"F1={g['f1']:.4f}  L1={g['recall_L1']}  L3={g['recall_L3']}"
            )
        # persist raw scores so further stats need no second test pass (saved BEFORE recording)
        sd = Path(f"artifacts/final_eval/{eval_split}")
        sd.mkdir(parents=True, exist_ok=True)
        np.savez(
            sd / f"{rid}.npz",
            ev_scores=ev_scores,
            vn_scores=vn_scores,
            ev_label=ev_label,
            ev_levels=ev_levels,
            uw=uw,
            ms_pred=ms_pred,
        )
        if args.test:
            reg.set_test_metrics(rid, per_seed[rid])

    # cross-seed summary
    pr_all = np.array([per_seed[r]["rank_all"]["pr_auc"] for r in FROZEN])
    print(f"\n=== h64_l2 across seeds: PR-AUC {pr_all.mean():.4f} +/- {pr_all.std():.4f} ===")
    print(f"headline seed {HEADLINE}: PR-AUC {per_seed[HEADLINE]['rank_all']['pr_auc']:.4f}")

    if args.test:
        write_report(per_seed, ms_m, d["manifest"], eval_split)
        print("\nreport -> docs/STAGE2_FINAL.md")
    else:
        print("\nDRY RUN ok — nothing written to the registry test slot.")
    return 0


def write_report(per_seed, ms_m, manifest, split):
    pr_all = np.array([per_seed[r]["rank_all"]["pr_auc"] for r in FROZEN])
    h = per_seed[HEADLINE]
    L = [
        "# ANOMLUME Stage 2.6 — Final test evaluation",
        "",
        (
            f"Frozen config h64_l2 (3 seeds), aggregation max-NLL, headline seed {HEADLINE}. "
            f"Split digest {manifest['split_digest'][:16]}. Test evaluated once (registry-enforced)."
        ),
        "",
        (
            f"**LSTM test PR-AUC = {pr_all.mean():.4f} +/- {pr_all.std():.4f}** "
            f"(headline {h['rank_all']['pr_auc']:.4f}, unique-seq {h['rank_uniq']['pr_auc']:.4f}, "
            f"ROC-AUC {h['rank_all']['roc_auc']:.4f})."
        ),
        "",
        (
            f"Bar: multiset (count) lookup F1 {ms_m['f1']:.4f} at FPR {ms_m['fpr']:.4%} "
            f"(FP {int(ms_m['fp'])}, FN {int(ms_m['fn'])}); 2-gram LM test PR-AUC 0.7691."
        ),
        "",
        "## LSTM operating points (headline seed; thresholds from val-normal)",
        "",
        "| target FPR | eval FPR | recall | precision | F1 | L1 recall | L2 recall | L3 recall |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for g in h["grid"]:

        def f(x):
            return "-" if x is None else f"{x:.3f}"

        L.append(
            f"| {g['target']:.4%} | {g['eval_fpr']:.4%} | {g['recall']:.4f} | {g['precision']:.4f} | "
            f"{g['f1']:.4f} | {f(g['recall_L1'])} | {f(g['recall_L2'])} | {f(g['recall_L3'])} |"
        )
    a = h["at_ms_fpr"]
    mc = a["mcnemar_vs_multiset"]
    L += [
        "",
        f"## Head-to-head at the multiset lookup's FPR ({ms_m['fpr']:.4%})",
        "",
        (
            f"LSTM: F1 {a['f1']:.4f}, recall {a['recall']:.4f}, precision {a['precision']:.4f} "
            f"(FP {int(a['fp'])}, FN {int(a['fn'])})."
        ),
        (
            f"McNemar LSTM vs multiset: b={mc['b']} (LSTM right, lookup wrong), c={mc['c']} (reverse), "
            f"p={mc['p_value']:.3g}."
        ),
        (
            f"L1 recall (same counts, new order) at this point: "
            f"{a['levels'].get(1, {}).get('recall_anom')}."
        ),
        "",
    ]
    Path("docs/STAGE2_FINAL.md").write_text("\n".join(L))


if __name__ == "__main__":
    raise SystemExit(main())
