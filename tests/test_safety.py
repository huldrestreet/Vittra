"""Unit tests for NaN-guard and rolling hardlink checkpoint snapshots (minagi/safety.py)."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import torch

from minagi.safety import assert_model_finite, assert_optimizer_finite, snapshot_weights_dir


class TestSafetyGuards(unittest.TestCase):
    def test_assert_model_finite_passes_clean_model(self):
        m = torch.nn.Linear(4, 4)
        assert_model_finite(m, val=0.63)
        assert_model_finite(m, val=None)

    def test_assert_model_finite_rejects_nan_val(self):
        m = torch.nn.Linear(4, 4)
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            assert_model_finite(m, val=float("nan"))

    def test_assert_model_finite_rejects_nan_parameter(self):
        m = torch.nn.Linear(4, 4)
        with torch.no_grad():
            m.weight[0, 0] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "weight"):
            assert_model_finite(m, val=0.5)

    def test_assert_model_finite_rejects_inf_buffer(self):
        m = torch.nn.BatchNorm1d(4)
        m.running_mean[0] = float("inf")
        with self.assertRaisesRegex(RuntimeError, "running_mean"):
            assert_model_finite(m, val=0.5)

    def test_assert_optimizer_finite_passes_and_rejects_nan(self):
        m = torch.nn.Linear(4, 4)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        loss = m(torch.ones(2, 4)).sum()
        loss.backward()
        opt.step()
        assert_optimizer_finite(opt)

        first_state = next(iter(opt.state.values()))
        first_state["exp_avg"].fill_(float("nan"))
        with self.assertRaisesRegex(RuntimeError, "optimizer"):
            assert_optimizer_finite(opt)

    def test_snapshot_weights_dir_hardlinks_and_prunes(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            w = tmp_path / "weights-test"
            w.mkdir()
            expert_file = w / "e00001.npz"
            expert_file.write_bytes(b"expert-payload")

            for i in range(1, 10):
                snap = snapshot_weights_dir(
                    w, step=i * 1000, keep_recent=6, keep_daily_days=1,
                    ts_override=f"20261218-09000{i}",
                )
                self.assertIsNotNone(snap)
                assert snap is not None
                self.assertTrue(snap.is_dir())

            snap_root = tmp_path / "weights-test_snapshots"
            remaining = sorted(p.name for p in snap_root.iterdir() if p.is_dir())
            self.assertEqual(len(remaining), 6)
            latest_file = snap_root / remaining[-1] / "e00001.npz"
            self.assertEqual(os.stat(expert_file).st_ino, os.stat(latest_file).st_ino)

    def test_snapshot_survives_atomic_replace(self):
        """Simulates minagi/store.py atomic .tmp + os.replace() overwrite after snapshot."""
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            w = tmp_path / "weights-test"
            w.mkdir()
            core = w / "core.npz"
            core.write_bytes(b"CLEAN_WEIGHTS")

            snap = snapshot_weights_dir(w, step=5000, keep_recent=6, ts_override="20261218-100000")
            self.assertIsNotNone(snap)
            assert snap is not None

            tmp = w / "core.npz.tmp"
            tmp.write_bytes(b"NEW_OVERWRITTEN_WEIGHTS")
            os.replace(tmp, core)

            self.assertEqual(core.read_bytes(), b"NEW_OVERWRITTEN_WEIGHTS")
            self.assertEqual((snap / "core.npz").read_bytes(), b"CLEAN_WEIGHTS")

    def test_snapshot_pruning_sorts_by_timestamp_after_rollback(self):
        """After rolling back to a lower step, newer snapshots must NOT be pruned by older higher steps."""
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            w = tmp_path / "weights-test"
            w.mkdir()
            (w / "core.npz").write_bytes(b"ok")

            snapshot_weights_dir(w, step=5700000, keep_recent=2, keep_daily_days=1, ts_override="20261218-040000")
            snapshot_weights_dir(w, step=5702000, keep_recent=2, keep_daily_days=1, ts_override="20261218-043000")
            s_new1 = snapshot_weights_dir(w, step=5156645, keep_recent=2, keep_daily_days=1, ts_override="20261218-100000")
            s_new2 = snapshot_weights_dir(w, step=5160000, keep_recent=2, keep_daily_days=1, ts_override="20261218-103000")
            assert s_new1 is not None and s_new2 is not None

            snap_root = tmp_path / "weights-test_snapshots"
            remaining = sorted(p.name for p in snap_root.iterdir() if p.is_dir())
            self.assertEqual(remaining, [s_new1.name, s_new2.name])

    def test_safe_torch_load_allows_tensors_and_rejects_arbitrary_pickle(self):
        """Legacy .pt loader must default to weights_only=True and refuse arbitrary pickle objects."""
        from minagi.recur import _safe_torch_load

        with tempfile.TemporaryDirectory() as td:
            clean_pt = Path(td) / "clean.pt"
            torch.save({"arch": "recur", "w": torch.ones(2, 2)}, clean_pt)
            loaded = _safe_torch_load(str(clean_pt), map_location="cpu")
            self.assertEqual(loaded["arch"], "recur")
            self.assertTrue(torch.equal(loaded["w"], torch.ones(2, 2)))

            unsafe_pt = Path(td) / "unsafe.pt"
            # Save an object with custom __reduce__ (arbitrary pickle payload)
            class _Boom:
                def __reduce__(self):
                    return (eval, ("1 + 1",))

            torch.save({"payload": _Boom()}, unsafe_pt)
            with self.assertRaisesRegex(RuntimeError, "Refused unsafe pickle"):
                _safe_torch_load(str(unsafe_pt), map_location="cpu")

    def test_hardlink_snapshot_immutable_after_atomic_overwrite(self):
        """Hardlink snapshots must retain exact SHA256 after subsequent atomic checkpoint writes."""
        import hashlib
        import json
        import numpy as np
        from minagi.store import _replace

        def sha256_file(p: Path) -> str:
            return hashlib.sha256(p.read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "weights-test"
            (wdir / "experts").mkdir(parents=True)
            manifest = wdir / "manifest.json"
            core = wdir / "core.npz"
            exp0 = wdir / "experts" / "e00000.npz"

            manifest.write_text(json.dumps({"step": 100, "n_experts": 1}), encoding="utf-8")
            np.savez(core, w=np.ones((4, 4), dtype=np.float32))
            np.savez(exp0, w1=np.full((4, 4), 2.0, dtype=np.float32))

            snap = snapshot_weights_dir(str(wdir), step=100, keep_recent=4)
            self.assertIsNotNone(snap)
            assert snap is not None
            snap_hashes = {
                "manifest.json": sha256_file(snap / "manifest.json"),
                "core.npz": sha256_file(snap / "core.npz"),
                "experts/e00000.npz": sha256_file(snap / "experts" / "e00000.npz"),
            }
            orig_inodes = {
                "manifest.json": (snap / "manifest.json").stat().st_ino,
                "core.npz": (snap / "core.npz").stat().st_ino,
                "experts/e00000.npz": (snap / "experts" / "e00000.npz").stat().st_ino,
            }

            # Simulate next checkpoint via Vittra's atomic tmp + os.replace path
            tmp_m = wdir / "manifest.json.tmp"
            tmp_m.write_text(json.dumps({"step": 200, "n_experts": 1}), encoding="utf-8")
            _replace(str(tmp_m), str(manifest))

            tmp_c = wdir / "core.tmp.npz"
            np.savez(tmp_c, w=np.full((4, 4), 9.0, dtype=np.float32))
            _replace(str(tmp_c), str(core))

            tmp_e = wdir / "experts" / "e00000.tmp.npz"
            np.savez(tmp_e, w1=np.full((4, 4), 7.0, dtype=np.float32))
            _replace(str(tmp_e), str(exp0))

            # Snapshot hashes must be byte-identical and inodes must have diverged
            for rel, expected_sha in snap_hashes.items():
                self.assertEqual(sha256_file(snap / rel), expected_sha, f"Snapshot mutated: {rel}")
                self.assertNotEqual((wdir / rel).stat().st_ino, orig_inodes[rel], f"In-place overwrite detected: {rel}")


if __name__ == "__main__":
    unittest.main()
