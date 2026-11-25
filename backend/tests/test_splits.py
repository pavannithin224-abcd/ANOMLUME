"""Tests for sequence building (events -> one ordered row per block) and leakage-safe splits."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from backend.ingestion.sequence_builder import build_block_sequences
from backend.ingestion.splits import PAD_ID, UNK_ID, assign_splits, make_splits

SEED = 42


# ---------------------------------------------------------------- fixtures
def write_events(path: Path, blocks: dict[str, list[int]], shuffle_seed: int = 0) -> None:
    rows, n = [], 0
    for blk, evs in blocks.items():
        for e in evs:
            n += 1
            rows.append((n, 1_000_000 + n, blk, e))
    random.Random(shuffle_seed).shuffle(rows)  # input order must not matter
    pq.write_table(
        pa.table(
            {
                "line_no": [r[0] for r in rows],
                "ts": [r[1] for r in rows],
                "block_id": [r[2] for r in rows],
                "event_id": pa.array([r[3] for r in rows], pa.int32()),
            }
        ),
        path,
    )


def write_labels(path: Path, labels: dict[str, str]) -> None:
    body = "BlockId,Label\r\n" + "".join(f"{b},{l}\r\n" for b, l in labels.items())
    path.write_bytes(body.encode())


def corpus(n_norm: int = 300, n_anom: int = 40):
    blocks, labels = {}, {}
    pats = [[2, 3, 4, 5], [2, 3, 4, 4, 5], [2, 3, 6, 4, 5], [2, 3, 4, 5, 7]]
    for i in range(n_norm):
        b = f"blk_{i:05d}"
        blocks[b] = list(pats[i % len(pats)])
        labels[b] = "Normal"
    for j in range(n_anom):
        b = f"blk_-{j + 1:05d}"
        # event 9 appears ONLY in anomalous blocks; half the anomalies are an exact copy of a
        # normal sequence (label noise that no sequence model can separate).
        blocks[b] = [2, 3, 9, 5] if j % 2 == 0 else [2, 3, 4, 5]
        labels[b] = "Anomaly"
    return blocks, labels


def build(tmp: Path, name: str = "run", shuffle_seed: int = 0, **kw):
    d = tmp / name
    d.mkdir(exist_ok=True)
    blocks, labels = corpus()
    write_events(d / "events.parquet", blocks, shuffle_seed)
    write_labels(d / "labels.csv", labels)
    build_block_sequences(d / "events.parquet", d / "labels.csv", d / "seq.parquet")
    out = make_splits(
        d / "seq.parquet",
        d / "sequences.parquet",
        d / "vocab.json",
        d / "manifest.json",
        seed=kw.pop("seed", SEED),
        train_frac=0.7,
        val_frac=0.1,
    )
    return d, out


# ---------------------------------------------------------------- sequence builder
def test_sequences_ordered_by_ts_then_line_no_regardless_of_input_order(tmp_path: Path):
    d = tmp_path
    pq.write_table(
        pa.table(
            {
                "line_no": [5, 2, 9, 7],
                "ts": [100, 100, 50, 100],  # line 9 earliest; 2,5,7 tie on ts
                "block_id": ["blk_1"] * 4,
                "event_id": pa.array([13, 11, 10, 12], pa.int32()),
            }
        ),
        d / "e.parquet",
    )
    write_labels(d / "l.csv", {"blk_1": "Normal"})
    build_block_sequences(d / "e.parquet", d / "l.csv", d / "s.parquet")
    (row,) = pq.read_table(d / "s.parquet").to_pylist()
    assert row["line_nos"] == [9, 2, 5, 7]
    assert row["event_ids"] == [10, 11, 13, 12]
    assert row["timestamps"] == [50, 100, 100, 100]
    assert (row["n_events"], row["t_start"], row["t_end"], row["label"]) == (4, 50, 100, 0)


def test_one_row_per_block_sorted_with_labels_and_hash(tmp_path: Path):
    blocks, labels = corpus(20, 4)
    write_events(tmp_path / "e.parquet", blocks)
    write_labels(tmp_path / "l.csv", labels)
    build_block_sequences(tmp_path / "e.parquet", tmp_path / "l.csv", tmp_path / "s.parquet")
    t = pq.read_table(tmp_path / "s.parquet")
    ids = t.column("block_id").to_pylist()
    assert ids == sorted(set(blocks))
    assert sum(t.column("label").to_pylist()) == 4
    h = {tuple(r["event_ids"]): r["seq_hash"] for r in t.to_pylist()}
    assert len(set(h.values())) == len(h)  # distinct sequences -> distinct hashes


def test_label_event_mismatch_raises(tmp_path: Path):
    blocks, labels = corpus(5, 1)
    write_events(tmp_path / "e.parquet", blocks)
    missing = dict(labels)
    missing.pop("blk_00000")
    write_labels(tmp_path / "l.csv", missing)
    with pytest.raises(ValueError, match="no label"):
        build_block_sequences(tmp_path / "e.parquet", tmp_path / "l.csv", tmp_path / "s.parquet")
    extra = dict(labels)
    extra["blk_99999"] = "Normal"
    write_labels(tmp_path / "l2.csv", extra)
    with pytest.raises(ValueError, match="no events"):
        build_block_sequences(tmp_path / "e.parquet", tmp_path / "l2.csv", tmp_path / "s2.parquet")


# ---------------------------------------------------------------- splits
def test_every_block_in_exactly_one_split(tmp_path: Path):
    d, _ = build(tmp_path)
    t = pq.read_table(d / "sequences.parquet").to_pylist()
    assert len(t) == len({r["block_id"] for r in t}) == 340
    assert {r["split"] for r in t} == {"train", "val", "test"}


def test_stratified_counts_match_rounding_rule(tmp_path: Path):
    d, _ = build(tmp_path)
    t = pq.read_table(d / "sequences.parquet").to_pylist()
    for label, n in ((0, 300), (1, 40)):
        n_tr, n_va = int(np.floor(n * 0.7 + 0.5)), int(np.floor(n * 0.1 + 0.5))
        got = {
            s: sum(1 for r in t if r["label"] == label and r["split"] == s)
            for s in ("train", "val", "test")
        }
        assert got == {"train": n_tr, "val": n_va, "test": n - n_tr - n_va}


def test_fit_eligible_is_train_and_normal_only(tmp_path: Path):
    d, _ = build(tmp_path)
    t = pq.read_table(d / "sequences.parquet").to_pylist()
    fit = [r for r in t if r["fit_eligible"]]
    assert fit and all(r["label"] == 0 and r["split"] == "train" for r in fit)
    assert all(not r["fit_eligible"] for r in t if r["label"] == 1)
    assert all(not r["fit_eligible"] for r in t if r["split"] != "train")


def test_split_is_independent_of_input_row_order_and_deterministic(tmp_path: Path):
    da, ma = build(tmp_path, "a", shuffle_seed=1)
    db, mb = build(tmp_path, "b", shuffle_seed=99)
    sa = {r["block_id"]: r["split"] for r in pq.read_table(da / "sequences.parquet").to_pylist()}
    sb = {r["block_id"]: r["split"] for r in pq.read_table(db / "sequences.parquet").to_pylist()}
    assert sa == sb
    assert ma["split_digest"] == mb["split_digest"]


def test_different_seed_changes_assignment(tmp_path: Path):
    d, _ = build(tmp_path, "s1")
    out2 = make_splits(
        d / "seq.parquet",
        d / "seq2.parquet",
        d / "v2.json",
        d / "m2.json",
        seed=7,
        train_frac=0.7,
        val_frac=0.1,
    )
    a = {r["block_id"]: r["split"] for r in pq.read_table(d / "sequences.parquet").to_pylist()}
    b = {r["block_id"]: r["split"] for r in pq.read_table(d / "seq2.parquet").to_pylist()}
    assert a != b
    assert out2["seed"] == 7


def test_assign_splits_unit_row_order_invariant():
    ids = np.array([f"b{i}" for i in range(100)])
    lab = np.array([i % 5 == 0 for i in range(100)], dtype=int)
    a = assign_splits(ids, lab, 3, 0.7, 0.1)
    perm = np.random.default_rng(0).permutation(100)
    b = assign_splits(ids[perm], lab[perm], 3, 0.7, 0.1)
    assert dict(zip(ids, a)) == dict(zip(ids[perm], b))


def test_vocab_built_from_fit_eligible_only(tmp_path: Path):
    d, _ = build(tmp_path)
    rows = pq.read_table(d / "sequences.parquet").to_pylist()
    train_events = {e for r in rows if r["fit_eligible"] for e in r["event_ids"]}
    vocab = json.loads((d / "vocab.json").read_text())
    assert {v["event_id"] for v in vocab["events"]} == train_events
    assert 9 not in train_events  # anomaly-only event
    # contiguous token ids from 2, ordered by original event id
    toks = [v["token_id"] for v in vocab["events"]]
    assert toks == list(range(2, 2 + len(train_events)))
    assert [v["event_id"] for v in vocab["events"]] == sorted(train_events)
    assert vocab["pad_id"] == PAD_ID == 0 and vocab["unk_id"] == UNK_ID == 1
    assert vocab["size"] == 2 + len(train_events)


def test_unseen_events_map_to_unk_and_pad_never_used(tmp_path: Path):
    d, _ = build(tmp_path)
    vocab = {
        v["event_id"]: v["token_id"] for v in json.loads((d / "vocab.json").read_text())["events"]
    }
    for r in pq.read_table(d / "sequences.parquet").to_pylist():
        assert len(r["token_ids"]) == len(r["event_ids"]) == r["n_events"]
        assert PAD_ID not in r["token_ids"]
        for e, tkn in zip(r["event_ids"], r["token_ids"], strict=True):
            assert tkn == vocab.get(e, UNK_ID)
        if 9 in r["event_ids"]:
            assert UNK_ID in r["token_ids"]


def test_duplicate_audit_matches_independent_recompute(tmp_path: Path):
    d, out = build(tmp_path)
    rows = pq.read_table(d / "sequences.parquet").to_pylist()
    train_seqs = {tuple(r["event_ids"]) for r in rows if r["fit_eligible"]}
    for split in ("val", "test"):
        for label, key in ((0, "normal"), (1, "anomalous")):
            sel = [r for r in rows if r["split"] == split and r["label"] == label]
            dup = sum(1 for r in sel if tuple(r["event_ids"]) in train_seqs)
            a = out["audit"][split][key]
            assert a["blocks"] == len(sel) and a["seq_in_train_normal"] == dup
    # anomalies that are exact copies of normal training sequences exist by construction
    all_anom = [r for r in rows if r["label"] == 1]
    conflict = sum(1 for r in all_anom if tuple(r["event_ids"]) in train_seqs)
    assert conflict > 0
    assert out["audit"]["anomalous_all_splits"]["seq_in_train_normal"] == conflict


def test_manifest_written_with_digest_and_counts(tmp_path: Path):
    d, out = build(tmp_path)
    m = json.loads((d / "manifest.json").read_text())
    assert m["seed"] == SEED and m["train_frac"] == 0.7 and m["val_frac"] == 0.1
    assert m["counts"]["train"]["normal"] == 210 and m["counts"]["train"]["anomalous"] == 28
    rows = sorted(
        (r["block_id"], r["split"]) for r in pq.read_table(d / "sequences.parquet").to_pylist()
    )
    expect = hashlib.sha256("\n".join(f"{b},{s}" for b, s in rows).encode()).hexdigest()
    assert m["split_digest"] == expect == out["split_digest"]
