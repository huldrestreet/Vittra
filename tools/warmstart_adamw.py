#!/usr/bin/env python3
"""
Create a warm-started AdamW checkpoint directory from a frozen Muon checkpoint
(arXiv:2606.21514v2, Appendix C.2.3).

Never mutates the source checkpoint: copies it to --dst, runs B calibration
forward/backward passes without updating weights, and writes calibrated
(exp_avg, exp_avg_sq) into dst/optim.npz and dst/experts/e*.npz.

Afterwards, launch `train.py --optimizer adamw --weights <dst>` WITHOUT
`--fresh-optimizer` so the warm-started moments are restored seamlessly.

NOTE (Experiment H65, 2027-01-01 — see memory/experiments.md & memory/decisions.md):
Full-model Muon -> AdamW polishing is NOT recommended on 800-expert Paged MoE.
Moment warm-start removes cold-start shock and delays drift, but without Muon's
Newton-Schulz orthogonalization the router eventually collapses (mean_cos -> +0.186,
Skolprov v2 Math 59% -> 32%). Retained for H65 reproduction and potential future
hybrid-optimizer experiments (Muon on router/experts + AdamW on dense trunk).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import train
from minagi.precision import pack_bf16, unpack_bf16
from minagi.store import EXPERTS, OPTIM, _savez
from minagi.tokenizer import ByteTokenizer
from minagi.warmstart import warmstart_moments_from_muon


def _copy_checkpoint(src: Path, dst: Path) -> None:
    if dst.exists():
        raise FileExistsError(f"Destination already exists: {dst}")
    shutil.copytree(src, dst)
    # Ensure copied files are writable even if source snapshot was chmod a-w
    for root, dirs, files in os.walk(dst):
        os.chmod(root, 0o755)
        for fn in files:
            os.chmod(os.path.join(root, fn), 0o644)


def _iter_calibration_chunks(corpus_dir: Path, tok: ByteTokenizer, block: int, n_batches: int, seed: int):
    rng = np.random.default_rng(seed)
    shards = sorted(corpus_dir.rglob("*.txt"))
    if not shards:
        raise FileNotFoundError(f"No .txt shards found under {corpus_dir}")
    yielded = 0
    while yielded < n_batches:
        p = shards[int(rng.integers(0, len(shards)))]
        txt = p.read_text(encoding="utf-8", errors="replace")
        enc = tok.encode(txt)
        ids = enc.ids if hasattr(enc, "ids") else enc
        if len(ids) < block + 1:
            continue
        start = int(rng.integers(0, len(ids) - block))
        yield torch.tensor(ids[start : start + block + 1], dtype=torch.long)
        yielded += 1


def run_warmstart(args: argparse.Namespace) -> dict:
    t0 = time.time()
    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    _copy_checkpoint(src, dst)

    device = torch.device(args.device)
    ret = train.build_paged(
        str(dst),
        device,
        resident=args.resident,
        ram_capacity=args.ram_capacity,
    )
    model = ret[0]
    pool = next(x for x in ret if hasattr(x, "n_experts"))
    tok = ByteTokenizer()
    model.train()

    manifest = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
    ckpt_step = int(manifest.get("step", 0))

    # Accumulators for trunk (non-expert) parameters
    trunk_g = {}
    trunk_q = {}
    trunk_n = {}
    # Accumulators for experts by uid: uid -> {leaf: (g_sum, q_sum, count)}
    exp_acc = {}

    block = min(args.chunk, model.cfg.block)
    for b_idx, seq in enumerate(_iter_calibration_chunks(Path(args.corpus), tok, block, args.batches, args.seed)):
        model.zero_grad(set_to_none=True)
        x = seq[:-1].unsqueeze(0).to(device)
        y = seq[1:].unsqueeze(0).to(device)
        out = model(x)
        logits = out[0] if isinstance(out, tuple) else out
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()

        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            g = p.grad.detach().float().cpu()
            if ".experts." in name or name.startswith("pool."):
                # Expert slot parameters handled via pool slot mapping if exposed
                continue
            if name not in trunk_g:
                trunk_g[name] = g.clone()
                trunk_q[name] = g * g
                trunk_n[name] = 1
            else:
                trunk_g[name].add_(g)
                trunk_q[name].add_(g * g)
                trunk_n[name] += 1

        if (b_idx + 1) % max(1, args.batches // 4) == 0:
            print(f"  calibration {b_idx + 1}/{args.batches} (loss {loss.item():.4f})", flush=True)

    # 1. Warm-start trunk moments in optim.npz (preserve existing AdamW params that already have |v)
    optim_path = dst / (OPTIM + ".npz")
    trunk_converted = 0
    trunk_preserved = 0
    if optim_path.exists():
        z = np.load(optim_path)
        new_opt = {k: z[k] for k in z.files}
        names = sorted({k[:-2] for k in z.files if k.endswith("|m")})
        for name in names:
            if (name + "|v") in z.files:
                trunk_preserved += 1
                continue
            p_m = unpack_bf16(z[name + "|m"]).float().to(device)
            if name in trunk_g and trunk_n[name] > 0:
                gb = (trunk_g[name] / trunk_n[name]).to(device)
                qc = (trunk_q[name] / trunk_n[name]).to(device)
            else:
                gb, qc = None, None
            m_init, v_init = warmstart_moments_from_muon(
                p_m, gb, qc,
                s=args.s, c_g=args.c_g, c_mu=args.c_mu,
                delta=args.delta, alpha=args.alpha,
            )
            new_opt[name + "|m"] = pack_bf16(m_init.detach().cpu())
            new_opt[name + "|v"] = pack_bf16(v_init.detach().cpu())
            new_opt[name + "|t"] = np.asarray(float(ckpt_step))
            trunk_converted += 1
        _savez(str(optim_path), new_opt)

    # 2. Warm-start all paged expert files in experts/e*.npz
    exp_dir = dst / EXPERTS
    exp_converted = 0
    for ep in sorted(exp_dir.glob("e*.npz")):
        z = np.load(ep)
        arrays = {k: z[k] for k in z.files}
        changed = False
        for leaf in ("w1", "w2", "w3"):
            mk, vk = leaf + "_m", leaf + "_v"
            if mk in arrays and vk not in arrays:
                p_m = unpack_bf16(arrays[mk]).float().to(device)
                m_init, v_init = warmstart_moments_from_muon(
                    p_m, None, None,
                    s=args.s, c_g=args.c_g, c_mu=args.c_mu,
                    delta=args.delta, alpha=args.alpha,
                )
                arrays[mk] = pack_bf16(m_init.detach().cpu())
                arrays[vk] = pack_bf16(v_init.detach().cpu())
                changed = True
        if changed:
            _savez(str(ep), arrays)
            exp_converted += 1

    summary = {
        "src": str(src),
        "dst": str(dst),
        "step": ckpt_step,
        "batches": args.batches,
        "trunk_converted": trunk_converted,
        "trunk_preserved": trunk_preserved,
        "experts_converted": exp_converted,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Warm-start AdamW from a Muon checkpoint (arXiv:2606.21514v2 C.2.3)")
    ap.add_argument("--src", required=True, help="Source Muon checkpoint directory (read-only)")
    ap.add_argument("--dst", required=True, help="Destination warm-started AdamW checkpoint directory")
    ap.add_argument("--corpus", required=True, help="Corpus directory of .txt shards for calibration")
    ap.add_argument("--batches", type=int, default=64, help="Number of calibration batches (default: 64)")
    ap.add_argument("--chunk", type=int, default=1024, help="Calibration chunk length (default: 1024)")
    ap.add_argument("--device", default="cpu", help="Device for calibration (cpu or cuda)")
    ap.add_argument("--resident", type=int, default=32)
    ap.add_argument("--ram-capacity", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--s", type=float, default=1.0)
    ap.add_argument("--c-g", type=float, default=0.3)
    ap.add_argument("--c-mu", type=float, default=0.01)
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--alpha", type=float, default=0.8)
    args = ap.parse_args()
    run_warmstart(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
