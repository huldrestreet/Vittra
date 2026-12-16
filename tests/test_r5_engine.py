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


def test_train_cli_wires_r5_yaml_keys():
    """Verify train.py binds all R5 YAML keys via _cfg(_c, ...) rather than hardcoded defaults."""
    src = (ROOT / "train.py").read_text(encoding="utf-8")
    required_bindings = (
        '"training.loop_practice_adaptive"',
        '"growth.maturation_after_steps"',
        '"training.sparrow_gate_value"',
        '"training.muon_polar"',
        '"pool.router_pid_ki"',
        '"growth.birth_trial_steps"',
        '"training.eval_chunk"',
        '"training.grad_accum"',
        '"training.answer_loss_weight"',
        '"--fresh-optimizer"',
    )
    for binding in required_bindings:
        assert binding in src, f"Missing YAML binding or flag in train.py: {binding}"


def test_effective_r5_cli_defaults_with_torch():
    """When torch is available, verify MINAGI_CONFIG=configs/r5_production.yaml resolves exact defaults."""
    pytest.importorskip("torch")
    import os
    env = os.environ.copy()
    env["MINAGI_CONFIG"] = str(ROOT / "configs" / "r5_production.yaml")
    code = (
        "import sys, train; "
        "import argparse; "
        "sys.argv = ['train.py', 'read', 'data/train']; "
        "import minagi.config as mc; c = mc.load(); "
        "assert mc.get(c, 'growth.maturation_after_steps') == 6000; "
        "assert mc.get(c, 'growth.birth_trial_steps') == 2250; "
        "assert bool(mc.get(c, 'training.loop_practice_adaptive')) is True; "
        "assert mc.get(c, 'training.chunk') == 4096"
    )
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env, check=True)


def test_practice_module_importable():
    pytest.importorskip("torch")
    import minagi.practice  # noqa: F401
