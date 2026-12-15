"""Regression tests for the consolidated Round 5 engine (v2.3.0)."""
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent


def test_r5_production_config_valid():
    cfg_path = ROOT / "configs" / "r5_production.yaml"
    assert cfg_path.is_file()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["model"]["context_end"] == 12288
    assert cfg["training"]["chunk"] == 4096
    assert cfg["training"]["grad_accum"] == 1
    assert cfg["training"]["muon_polar"] == "ns5"
    assert cfg["training"]["answer_loss_weight"] == 1.0
    assert cfg["training"]["eval_chunk"] == 0
    assert cfg["pool"]["router_pid_ki"] == 0.0
    assert cfg["growth"]["birth_mode"] == "guild_voice"
    assert cfg["growth"]["birth_router_jitter"] == 0.35
    assert cfg["growth"]["birth_trial_steps"] == 2250
    assert cfg["growth"]["maturation_after_steps"] == 6000


def test_answer_weight_mask_mean_one():
    torch = pytest.importorskip("torch")
    from minagi.recur import _answer_weight_mask

    # "Berakna 2+2.\nSvar: 4\nNext"
    raw = list(b"Berakna 2+2.\nSvar: 4\nNext")
    idx = torch.tensor([raw], dtype=torch.long)
    w = _answer_weight_mask(idx, idx, weight=2.0)
    assert w.shape == idx.shape
    assert abs(float(w.mean().item()) - 1.0) < 1e-5
    # Bytes after 'Svar:' up to '\n' should have strictly higher weight than prompt bytes
    assert float(w[0, 19].item()) > float(w[0, 0].item())


def test_train_cli_has_r5_flags():
    src = (ROOT / "train.py").read_text(encoding="utf-8")
    for flag in (
        "--eval-chunk",
        "--answer-loss-weight",
        "--muon-polar",
        "--sparrow-gate-value",
        "--maturation-after-steps",
        "--birth-router-jitter",
    ):
        assert flag in src, f"Missing CLI flag in train.py: {flag}"


def test_practice_module_importable():
    pytest.importorskip("torch")
    import minagi.practice  # noqa: F401
