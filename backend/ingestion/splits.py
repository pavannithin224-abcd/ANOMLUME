"""Leakage-safe, reproducible block-level splits and a train-only vocabulary.

Protocol (docs/STAGE1_PLAN.md section 4):
* The unit is the block; each block lands in exactly one of train / val / test.
* Stratified by label, seeded, and independent of row order (blocks are put in canonical
  block_id order before the seeded permutation).
* ``fit_eligible`` = train AND normal. Only these blocks may be used to fit anything
  (model weights, vocabulary, baselines). Anomalous train blocks are kept but never fitted.
* The vocabulary is built from fit-eligible blocks only; any other event maps to UNK, so
  events seen only in anomalies / val / test stay a genuine novelty signal.
* Ids: 0 = PAD, 1 = UNK, real events 2.. in order of original (Drain) event id.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

PAD_ID = 0
UNK_ID = 1
FIRST_EVENT_TOKEN = 2
SPLITS = ("train", "val", "test")


def _round_half_up(x: float) -> int:
    return int(np.floor(x + 0.5))


def assign_splits(block_ids, labels, seed: int, train_frac: float, val_frac: float) -> np.ndarray:
    """Stratified split labels ('train'/'val'/'test') aligned with the input order."""
    ids = np.asarray(block_ids).astype(str)
    lab = np.asarray(labels)
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("block ids must be unique")
    out = np.empty(len(ids), dtype=object)
    rng = np.random.default_rng(seed)
    for cls in sorted(set(lab.tolist())):
        idx = np.flatnonzero(lab == cls)
        idx = idx[np.argsort(ids[idx], kind="stable")]  # canonical order: not input order
        idx = idx[rng.permutation(len(idx))]
        n = len(idx)
        n_tr, n_va = _round_half_up(n * train_frac), _round_half_up(n * val_frac)
        out[idx[:n_tr]] = "train"
        out[idx[n_tr : n_tr + n_va]] = "val"
        out[idx[n_tr + n_va :]] = "test"
    return out


def _flat(col: pa.ChunkedArray):
    arr = col.combine_chunks()
    lengths = pc.list_value_length(arr).to_numpy(zero_copy_only=False).astype(np.int64)
    values = arr.flatten().to_numpy(zero_copy_only=False)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    return values, lengths, offsets


def _count_audit(mask_blocks: np.ndarray, hashes: np.ndarray, train_hashes: np.ndarray) -> dict:
    n = int(mask_blocks.sum())
    dup = int(np.isin(hashes[mask_blocks], train_hashes).sum()) if n else 0
    return {
        "blocks": n,
        "seq_in_train_normal": dup,
        "pct_seq_in_train_normal": round(100.0 * dup / n, 2) if n else 0.0,
    }


def make_splits(
    sequences_in: str | Path,
    sequences_out: str | Path,
    vocab_out: str | Path,
    manifest_out: str | Path,
    *,
    seed: int,
    train_frac: float,
    val_frac: float,
) -> dict:
    """Add split / fit_eligible / token_ids columns, write vocab + manifest, return manifest."""
    sequences_in, sequences_out = Path(sequences_in), Path(sequences_out)
    vocab_out, manifest_out = Path(vocab_out), Path(manifest_out)
    table = pq.read_table(sequences_in)

    block_ids = np.array(table.column("block_id").to_pylist())
    label = table.column("label").to_numpy().astype(np.int64)
    split = assign_splits(block_ids, label, seed, train_frac, val_frac)
    fit = (split == "train") & (label == 0)

    values, lengths, offsets = _flat(table.column("event_ids"))
    elem_fit = np.repeat(fit, lengths)
    train_events, train_counts = np.unique(values[elem_fit], return_counts=True)
    lookup = np.full(int(values.max()) + 1, UNK_ID, dtype=np.int32)
    lookup[train_events] = FIRST_EVENT_TOKEN + np.arange(len(train_events), dtype=np.int32)
    tokens = lookup[values]
    token_col = pa.ListArray.from_arrays(
        pa.array(offsets.astype(np.int32), pa.int32()), pa.array(tokens, pa.int32())
    )

    out = table.append_column("split", pa.array(split.tolist(), pa.string()))
    out = out.append_column("fit_eligible", pa.array(fit, pa.bool_()))
    out = out.append_column("token_ids", token_col)

    # ---- audit: sequence overlap with the fit set (hashes computed in DuckDB; collisions at
    # 64 bits are negligible for 575k sequences) and novelty (UNK) rates.
    hashes = table.column("seq_hash").to_numpy().astype(np.uint64)
    train_hashes = np.unique(hashes[fit])
    block_of_elem = np.repeat(np.arange(len(lengths)), lengths)
    has_unk = np.bincount(block_of_elem, weights=(tokens == UNK_ID), minlength=len(lengths)) > 0
    audit: dict = {}
    for s in ("val", "test"):
        audit[s] = {}
        for lab, key in ((0, "normal"), (1, "anomalous")):
            sel = (split == s) & (label == lab)
            a = _count_audit(sel, hashes, train_hashes)
            a["with_unk_event"] = int((has_unk & sel).sum())
            audit[s][key] = a
    anom = label == 1
    audit["anomalous_all_splits"] = _count_audit(anom, hashes, train_hashes)
    audit["anomalous_all_splits"]["with_unk_event"] = int((has_unk & anom).sum())
    audit["distinct_sequences"] = {
        "all": len(np.unique(hashes)),
        "fit_eligible": len(train_hashes),
        "normal_blocks": int((label == 0).sum()),
    }

    counts = {
        s: {
            "normal": int(((split == s) & (label == 0)).sum()),
            "anomalous": int(((split == s) & (label == 1)).sum()),
        }
        for s in SPLITS
    }
    pairs = sorted(zip(block_ids.tolist(), split.tolist(), strict=True))
    digest = hashlib.sha256("\n".join(f"{b},{s}" for b, s in pairs).encode()).hexdigest()

    vocab = {
        "pad_id": PAD_ID,
        "unk_id": UNK_ID,
        "size": FIRST_EVENT_TOKEN + len(train_events),
        "built_from": "fit_eligible blocks (train split, normal label) only",
        "events": [
            {"event_id": int(e), "token_id": FIRST_EVENT_TOKEN + i, "train_count": int(c)}
            for i, (e, c) in enumerate(zip(train_events, train_counts, strict=True))
        ],
    }
    manifest = {
        "seed": seed,
        "train_frac": train_frac,
        "val_frac": val_frac,
        "test_frac": round(1 - train_frac - val_frac, 10),
        "n_blocks": len(block_ids),
        "counts": counts,
        "fit_eligible_blocks": int(fit.sum()),
        "vocab_size": vocab["size"],
        "split_digest": digest,
        "audit": audit,
    }

    sequences_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = sequences_out.with_name(sequences_out.name + ".tmp")
    pq.write_table(out, tmp, compression="zstd")
    os.replace(tmp, sequences_out)
    vocab_out.write_text(json.dumps(vocab, indent=2))
    manifest_out.write_text(json.dumps(manifest, indent=2))
    return manifest
