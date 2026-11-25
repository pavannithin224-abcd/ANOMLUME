"""Tests for the experiment registry (SQLite) and the test-once enforcement."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.evaluation.registry import Registry


def test_record_and_read_run(tmp_path: Path):
    reg = Registry(tmp_path / "e.sqlite")
    reg.add_run(
        "r1",
        kind="baseline",
        config={"name": "multiset"},
        seed=0,
        split_digest="abc",
        vocab_hash="v",
        git_commit="g",
    )
    reg.set_val_metrics("r1", {"pr_auc": 0.9})
    row = reg.get("r1")
    assert row["kind"] == "baseline" and row["config"]["name"] == "multiset"
    assert row["val_metrics"]["pr_auc"] == 0.9
    assert row["test_evaluated_at"] is None


def test_declare_then_single_test_eval(tmp_path: Path):
    reg = Registry(tmp_path / "e.sqlite")
    reg.add_run(
        "r1", kind="baseline", config={}, seed=0, split_digest="d", vocab_hash="v", git_commit="g"
    )
    reg.declare_test_set(["r1"])  # frozen list, before any test number is read
    reg.set_test_metrics("r1", {"f1": 0.98})
    assert reg.get("r1")["test_metrics"]["f1"] == 0.98
    assert reg.get("r1")["test_evaluated_at"] is not None


def test_second_test_eval_refused(tmp_path: Path):
    reg = Registry(tmp_path / "e.sqlite")
    reg.add_run(
        "r1", kind="baseline", config={}, seed=0, split_digest="d", vocab_hash="v", git_commit="g"
    )
    reg.declare_test_set(["r1"])
    reg.set_test_metrics("r1", {"f1": 0.98})
    with pytest.raises(ValueError, match="already"):
        reg.set_test_metrics("r1", {"f1": 0.99})


def test_test_eval_without_declaration_refused(tmp_path: Path):
    reg = Registry(tmp_path / "e.sqlite")
    reg.add_run(
        "r1", kind="baseline", config={}, seed=0, split_digest="d", vocab_hash="v", git_commit="g"
    )
    with pytest.raises(ValueError, match="not declared"):
        reg.set_test_metrics("r1", {"f1": 0.98})


def test_persists_across_instances(tmp_path: Path):
    p = tmp_path / "e.sqlite"
    Registry(p).add_run(
        "r1",
        kind="lstm",
        config={"h": 128},
        seed=1,
        split_digest="d",
        vocab_hash="v",
        git_commit="g",
    )
    assert Registry(p).get("r1")["config"]["h"] == 128
