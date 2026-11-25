"""Build per-block sequences, labels, leakage-safe splits, vocabulary and the split manifest.

Usage: PYTHONPATH=. uv run python scripts/build_sequences.py [--config configs/stage1.yaml]
Inputs : datasets/interim/events.parquet, datasets/raw/anomaly_label.csv
Outputs: datasets/interim/block_sequences.parquet (pre-split),
         datasets/processed/sequences.parquet, vocab.json, splits_manifest.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from backend.ingestion.sequence_builder import build_block_sequences
from backend.ingestion.splits import make_splits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage1.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    paths, split = cfg["paths"], cfg["split"]
    processed = Path(paths["processed"])
    pre = Path(paths["interim"]) / "block_sequences.parquet"

    t0 = time.perf_counter()
    r = build_block_sequences(
        paths["events"],
        cfg["dataset"]["label_csv"],
        pre,
        memory_limit=cfg["duckdb"]["memory_limit"],
    )
    print(f"[{time.perf_counter() - t0:6.1f}s] block sequences: {r}", flush=True)

    m = make_splits(
        pre,
        paths["sequences"],
        processed / "vocab.json",
        processed / "splits_manifest.json",
        seed=cfg["seed"],
        train_frac=split["train_frac"],
        val_frac=split["val_frac"],
    )
    print(f"[{time.perf_counter() - t0:6.1f}s] splits done", flush=True)
    print(
        json.dumps(
            {
                k: m[k]
                for k in (
                    "seed",
                    "n_blocks",
                    "counts",
                    "fit_eligible_blocks",
                    "vocab_size",
                    "split_digest",
                )
            },
            indent=2,
        )
    )
    print(json.dumps(m["audit"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
