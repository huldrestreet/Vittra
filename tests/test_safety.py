"""Unit tests for NaN-guard and rolling hardlink checkpoint snapshots (minagi/safety.py)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from minagi.safety import assert_model_finite, snapshot_weights_dir


def test_assert_model_finite_passes_clean_model():
    m = torch.nn.Linear(4, 4)
    assert_model_finite(m, val=0.63)
    assert_model_finite(m, val=None)


def test_assert_model_finite_rejects_nan_val():
    m = torch.nn.Linear(4, 4)
    with pytest.raises(RuntimeError, match="non-finite"):
        assert_model_finite(m, val=float("nan"))


def test_assert_model_finite_rejects_nan_parameter():
    m = torch.nn.Linear(4, 4)
    with torch.no_grad():
        m.weight[0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="weight"):
        assert_model_finite(m, val=0.5)


def test_assert_model_finite_rejects_inf_buffer():
    m = torch.nn.BatchNorm1d(4)
    m.running_mean[0] = float("inf")
    with pytest.raises(RuntimeError, match="running_mean"):
        assert_model_finite(m, val=0.5)


def test_snapshot_weights_dir_hardlinks_and_prunes(tmp_path: Path):
    w = tmp_path / "weights-test"
    w.mkdir()
    expert_file = w / "e00001.npz"
    expert_file.write_bytes(b"expert-payload")

    for i in range(1, 10):
        snap = snapshot_weights_dir(w, step=i * 1000, keep_recent=6, keep_daily_days=1)
        assert snap is not None and snap.is_dir()

    snap_root = tmp_path / "weights-test_snapshots"
    remaining = sorted(p.name for p in snap_root.iterdir() if p.is_dir())
    assert len(remaining) == 6
    latest_file = snap_root / remaining[-1] / "e00001.npz"
    assert os.stat(expert_file).st_ino == os.stat(latest_file).st_ino
