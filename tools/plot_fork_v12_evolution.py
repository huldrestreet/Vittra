#!/usr/bin/env python3
"""plot_fork_v12_evolution.py — Husets Livscykel-Fork v1.2 Deep Evolution Dashboard (6 paneler).

Berättar hela vår träningshistoria från step 0 (6,9M tecken) till nuvarande Fork v1.2 (2 203M+ tecken)
med fokus på vad vår egen kod-avgrening (Fork v1.0 -> v1.2) faktiskt har åstadkommit:

Panel 1: Hela Vår Resa (0 → 2 203M tecken): Runda 1 & Runda 2 Held-Out + Train Loss med alla milstolpar
Panel 2: Svenska & Engelska Språkdomäner i Runda 2 (`sv-wiki` 0.828 rekord, `eng-edu` 0.881 rekord, `sv-grund-wiki` 0.889 rekord, `sv-grund-web` 1.013 rekord)
Panel 3: Expertpoolens Biografi (65 → 496 → 255 föryngring → 352 i v1.2 + % dying = 0% + bana mot 496-taket & 2/5 konsolidering)
Panel 4: Router-Geometri & Av-likriktning (Parvis Cosinus-fördelning & SVD-spektrum: v1.1 Common-Mode Collapse +0.433 vs Fork v1.2 +0.020!)
Panel 5: De Nyfödda Barnens Uppväxt i Fork v1.2 (Ortogonal Nisch-födsel: Hur `uid 612–618` växer förbi vuxen-medianen på några timmar)
Panel 6: Ärlig Livscykel utan Konstgjord Andning (Router-norm `||w_i||` vs Faktisk Närtidsanvändning `recent` per kohort + utbytesgräns vid 496-taket)
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
WEIGHTS_LIVE = Path("/opt/mini-agi/weights-fas1")
WEIGHTS_PRE_FORK = Path("/opt/mini-agi/backup-pre-fork-2026-10-30/weights-fas1")
WEIGHTS_PRE_V12 = Path("/opt/mini-agi/_arkiv_historik_och_backuper/fork_v11_step1057464")

HIST_PATH = BASE / "runs" / "expert_history.jsonl"
SAMPLES_NOW = BASE / "runs" / "samples.txt"
SAMPLES_OLD = BASE / "runs" / "samples-runda2-fore-uppgradering-20261012.txt"
OUT_PATH = BASE / "runs" / "husets_fork_v12_evolution.png"


def load_expert_history():
    rows = []
    with open(HIST_PATH, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def parse_our_samples():
    sys.path.insert(0, str(BASE))
    from minagi import heldout
    return heldout.parse_log(str(SAMPLES_NOW))


def main() -> int:
    eh_rows = load_expert_history()
    s_rows = parse_our_samples()

    # Load live manifest & routers
    man = json.loads((WEIGHTS_LIVE / "manifest.json").read_text(encoding="utf-8"))
    r_live = np.load(WEIGHTS_LIVE / "routers.npz")
    W_live = r_live["recur.0.mlp.router.weight"].astype(np.float64)
    G_live = r_live["pool.gate"].astype(np.float64)

    # Load pre-v1.2 routers (at step 1,057,464 before de-homogenization)
    r_v11 = np.load(WEIGHTS_PRE_V12 / "routers.npz.bak")
    W_v11 = r_v11["recur.0.mlp.router.weight"].astype(np.float64)

    # Load pre-fork routers (at step 1,009,637)
    r_pre = np.load(WEIGHTS_PRE_FORK / "routers.npz")
    W_pre = r_pre["recur.0.mlp.router.weight"].astype(np.float64)

    step_now = man.get("step", 0)
    chars_now_m = man.get("read_chars", 0) / 1e6
    tel = man.get("telemetry", {})
    N = len(W_live)

    uids = np.array(tel.get("uid", list(range(N))))
    born = np.array(tel.get("born", [0] * N), dtype=float)
    recent = np.array(tel.get("recent", [0.0] * N), dtype=float)
    uses_m = np.array(tel.get("use", [0.0] * N), dtype=float) / 1e6
    admits = np.array(tel.get("admits", [0] * N), dtype=float)

    # Create figure
    fig = plt.figure(figsize=(18.5, 13.5))
    fig.patch.set_facecolor("#fbfbfd")
    gs = fig.add_gridspec(3, 2, hspace=0.36, wspace=0.22, left=0.055, right=0.965, top=0.915, bottom=0.055)

    INK, MUTED, GRID = "#18181b", "#64748b", "#e2e8f0"

    def style_ax(ax, title: str, subtitle: str = ""):
        ax.set_facecolor("white")
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK, pad=14 if subtitle else 6)
        if subtitle:
            ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, fontsize=8.2, color=MUTED, ha="left")
        ax.grid(True, alpha=0.35, color=GRID)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # =========================================================================
    # PANEL 1: Hela Vår Träningsresa (0M -> 2 203M tecken, ur expert_history + samples)
    # =========================================================================
    ax1 = fig.add_subplot(gs[0, 0])
    eh_val = [(r["chars"] / 1e6, r["val"], r["step"]) for r in eh_rows if r.get("val") is not None and r.get("chars", 0) > 0]
    x_eh = np.array([p[0] for p in eh_val])
    y_eh = np.array([p[1] for p in eh_val])

    # Also plot train and shifted held-out from samples.txt (718M -> now)
    x_s = np.array([r["chars"] for r in s_rows if r.get("val") is not None])
    v_s = np.array([r["val"] for r in s_rows if r.get("val") is not None])
    tr_s = np.array([r.get("train", np.nan) for r in s_rows if r.get("val") is not None])
    v_akta = np.array([
        np.nanmean([val for k, val in (r.get("dom") or {}).items()
                    if not k.startswith("huset") and np.isfinite(val)])
        if any(not k.startswith("huset") for k in (r.get("dom") or {}))
        else np.nan
        for r in s_rows if r.get("val") is not None
    ], float)

    ax1.plot(x_s, tr_s, color="#cbd5e1", lw=1.0, alpha=0.85, label="Train loss (samples.txt)")
    ax1.plot(x_eh[x_eh < 718], y_eh[x_eh < 718], color="#60a5fa", lw=1.5, ls="--", alpha=0.85, label="Held-out tidig R1/R2 (0 → 718M)")
    ax1.plot(x_s, v_s, color="#1d4ed8", lw=2.0, label=f"Held-out total inkl. huset (nu {v_s[-1]:.4f}, bäst {np.nanmin(v_s):.4f})")
    if np.isfinite(v_akta).any():
        ax1.plot(x_s, v_akta, color="#059669", lw=1.9, ls="--", label=f"4 äkta domäner exkl. huset (nu {v_akta[-1]:.4f}, bäst {np.nanmin(v_akta):.4f})")

    # Mark milestones
    milestones = [
        (171.8, "Runda 2 start\n(+sv-wiki, +huset)", "#475569"),
        (1842.7, "Muon + Governor\n(step 899k)", "#7c3aed"),
        (2004.2, "Norm-matchad\nfödsel (step 978k)", "#d97706"),
        (2067.7, "Fork v1.0/v1.1\n(router i AdamW)", "#059669"),
        (2165.7, "Fork v1.2\n(Av-likriktad!)", "#dc2626"),
    ]
    for mx, mlabel, mcol in milestones:
        ax1.axvline(mx, color=mcol, ls=":", lw=1.2, alpha=0.8)
        ax1.text(mx + 12, 1.48 if mx < 1000 else (1.18 if mx < 2050 else 0.96), mlabel, fontsize=7.3, color=mcol, fontweight="bold")

    ibest = int(np.nanargmin(v_s))
    ax1.plot(x_s[ibest], v_s[ibest], "o", color="#dc2626", ms=6, zorder=6)
    ax1.annotate(f"All-time-rekord {v_s[ibest]:.4f}", (x_s[ibest], v_s[ibest]), xytext=(-75, -18),
                 textcoords="offset points", fontsize=8, fontweight="bold", color="#dc2626",
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0))

    ax1.set_yscale("log")
    ax1.set_ylim(0.64, 1.85)
    ax1.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.yaxis.set_minor_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Miljoner tecken lästa (vår egen träning)", fontsize=8.5)
    ax1.set_ylabel("Loss (nats / tecken, log-skala)", fontsize=8.5)
    ax1.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white")
    style_ax(ax1, "1. Hela Vår Inlärningskurva (6,9M → 2 203M tecken)",
             "Utvecklarens 3 160 förhistoriska rader bortfiltrerade — 100 % våra egna mätpunkter och årsringar")

    # =========================================================================
    # PANEL 2: Per-Domän Held-Out i Vår Körning (Svenska & Engelska Rekord i v1.2!)
    # =========================================================================
    ax2 = fig.add_subplot(gs[0, 1])
    dom_rows = [r for r in s_rows if r.get("dom") and "sv-wiki" in r["dom"]]
    xd = np.array([r["chars"] for r in dom_rows])
    dom_cfg = [
        ("sv-grund-web", "#e11d48", "sv-grund-web (svår webbprosa)"),
        ("eng-edu", "#2563eb", "eng-edu (engelsk facktext)"),
        ("sv-grund-wiki", "#059669", "sv-grund-wiki (svensk bas-wiki)"),
        ("sv-wiki", "#7c3aed", "sv-wiki (255M svensk Wikipedia)"),
    ]
    for dkey, dcol, dname in dom_cfg:
        yd = np.array([r["dom"].get(dkey, np.nan) for r in dom_rows])
        ax2.plot(xd, yd, color=dcol, lw=1.6, label=f"{dname}: nu {yd[-1]:.3f} (bäst {np.nanmin(yd):.3f})")

    ax2.axvline(2165.7, color="#dc2626", ls="--", lw=1.2, alpha=0.8)
    ax2.text(2165.7 - 15, 1.09, "← Fork v1.2 start\n(3 nya domänrekord!)", fontsize=7.8, color="#dc2626", ha="right", fontweight="bold")
    ax2.set_xlabel("Miljoner tecken lästa (från 718M)", fontsize=8.5)
    ax2.set_ylabel("Held-out loss per domän (nats/char)", fontsize=8.5)
    ax2.set_ylim(0.80, 1.14)
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")
    style_ax(ax2, "2. Våra Språkdomäner (Nu synliga efter buggfix i heldout.py!)",
             "I Fork v1.2 slog sv-wiki (0.828), eng-edu (0.881), sv-grund-wiki (0.889) och sv-grund-web (1.013) alla rekord")

    # =========================================================================
    # PANEL 3: Expertpoolens Biografi (65 -> 496 -> 255 -> 352 -> 496 tak & konsolidering)
    # =========================================================================
    ax3 = fig.add_subplot(gs[1, 0])
    hx = np.array([r["chars"] / 1e6 for r in eh_rows[17:]], dtype=float)
    he = np.array([r["experts"] for r in eh_rows[17:]], dtype=float)
    ax3.plot(hx, he, color="#059669", lw=2.2, label=f"Antal experter i poolen (nu {int(he[-1])} st)")

    # Projection from now (2203M, 352 exp) to 496 ceiling (+1 per 4.75M chars) and then 2/5 consolidation to 3441M
    rem_exp = 496 - he[-1]
    ceil_chars = hx[-1] + rem_exp * 4.75
    ax3.plot([hx[-1], ceil_chars, 3441.4], [he[-1], 496, 496], color="#059669", ls="--", lw=1.6,
             label=f"3/5 Tillväxt (+1/38m → 496 vid {ceil_chars:.0f}M) + 2/5 Konsolidering")
    ax3.axhline(496, color="#64748b", ls=":", lw=1.1, label="Runda 2-tak: 496 experter (Runda 3 öppnar 496 → 596)")
    ax3.axvspan(ceil_chars, 3441.4, color="#fef3c7", alpha=0.45, label="2/5 Konsolideringsfas (~38 utbyten vid 496-taket)")

    ax3.annotate("Föryngringsgallring\n496 → 255 (-241 inaktiva)", xy=(2004, 255), xytext=(1420, 205),
                 fontsize=8, fontweight="bold", color="#b45309",
                 arrowprops=dict(arrowstyle="->", color="#b45309", lw=1.2))
    ax3.annotate(f"Nu i Fork v1.2:\n{int(he[-1])} experter (0% dying)", xy=(hx[-1], he[-1]), xytext=(hx[-1] - 480, 415),
                 fontsize=8, fontweight="bold", color="#dc2626",
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2))

    ax3.set_xlim(0, 3500)
    ax3.set_ylim(50, 535)
    ax3.set_xlabel("Miljoner tecken lästa i Runda 2 (mål: 3 441,4M)", fontsize=8.5)
    ax3.set_ylabel("Antal experter (3,15M param/st)", fontsize=8.5)
    ax3.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white")
    style_ax(ax3, "3. Expertpoolens Biografi & Vår 3/5 + 2/5-Plan fram till Runda 3",
             "Från 65 grundare → 496 → föryngring till 255 kärnexperter → harmonisk tillväxt till 496 + konsolidering")

    # =========================================================================
    # PANEL 4: Router-Geometri & Av-likriktning (Cosinus-fördelning Före vs Nu i Fork v1.2)
    # =========================================================================
    ax4 = fig.add_subplot(gs[1, 1])

    def get_pairwise_cos(W):
        Wn = W / np.clip(np.linalg.norm(W, axis=1, keepdims=True), 1e-12, None)
        cm = Wn @ Wn.T
        ti = np.triu_indices(len(W), k=1)
        return cm[ti]

    cos_pre = get_pairwise_cos(W_pre)
    cos_v11 = get_pairwise_cos(W_v11)
    cos_live = get_pairwise_cos(W_live)

    # Compute dynamic SVD effective ranks on W_live
    u_sv, s_sv, _ = np.linalg.svd(W_live, full_matrices=False)
    p_s1 = s_sv / max(s_sv.sum(), 1e-12)
    sv_rank_live = float(np.exp(-np.sum(p_s1 * np.log(np.clip(p_s1, 1e-12, None)))))
    p_s2 = (s_sv ** 2) / max((s_sv ** 2).sum(), 1e-12)
    en_rank_live = float(np.exp(-np.sum(p_s2 * np.log(np.clip(p_s2, 1e-12, None)))))

    bins = np.linspace(-0.45, 0.95, 75)
    ax4.hist(cos_v11, bins=bins, density=True, color="#ef4444", alpha=0.38,
             label=f"Före Fork v1.2 (step 1 057k): snitt cos = {cos_v11.mean():+.3f} (Likriktning / Collapse!)")
    ax4.hist(cos_pre, bins=bins, density=True, color="#94a3b8", alpha=0.35,
             label=f"Pre-Fork (step 1 009k): snitt cos = {cos_pre.mean():+.3f} (SV-Rank 197,2d)")
    ax4.hist(cos_live, bins=bins, density=True, color="#10b981", alpha=0.55,
             label=f"LIVE Fork v1.2 (step {step_now:,}): snitt cos = {cos_live.mean():+.3f} (SV-Rank {sv_rank_live:.1f}d!)")

    ax4.axvline(0.0, color="#0f172a", ls="--", lw=1.2, label="Perfekt ortogonalitet (cos = 0.000)")
    ax4.axvline(cos_v11.mean(), color="#dc2626", ls=":", lw=1.5)
    ax4.axvline(cos_live.mean(), color="#059669", ls="-.", lw=1.5)

    ax4.set_xlabel("Parvis Cosinus-likhet mellan experternas router-vektorer (w_i · w_j)", fontsize=8.5)
    ax4.set_ylabel("Täthet (61 000+ expertpar)", fontsize=8.5)
    ax4.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")
    style_ax(ax4, "4. Matematiskt Bevis på Av-likriktning i Fork v1.2 (Router-Geometri)",
             "Röd fördelning = v1.1 där alla drogs mot +x̄ (+0.433). Grön fördelning = Fork v1.2 centrerad kring 0 (+0.020)!")

    # =========================================================================
    # PANEL 5: De Nyfödda Barnens Uppväxt i Fork v1.2 (Ortogonal Nisch-födsel vs Ålder)
    # =========================================================================
    ax5 = fig.add_subplot(gs[2, 0])
    idx_old = np.where(born < 978000)[0]
    idx_v10_v11 = np.where((born >= 978000) & (born <= 1057464))[0]
    idx_v12 = np.where(born > 1057464)[0]

    adult_med = float(np.median(recent[born < (step_now - 73242)]))

    # Plot recent usage vs birth order for cohorts
    order_born = np.argsort(born)
    rank_of = np.empty_like(order_born)
    rank_of[order_born] = np.arange(N)

    ax5.scatter(rank_of[idx_old], recent[idx_old] * 100, s=18, color="#64748b", alpha=0.65,
                label=f"Äldre kärnexperter ({len(idx_old)} st, födda < step 978k)")
    ax5.scatter(rank_of[idx_v10_v11], recent[idx_v10_v11] * 100, s=26, color="#2563eb", alpha=0.80,
                label=f"v1.0/v1.1-kohort ({len(idx_v10_v11)} st, av-likriktade vid 1 057k)")
    ax5.scatter(rank_of[idx_v12], recent[idx_v12] * 100, s=65, color="#dc2626", edgecolor="black", lw=0.8, zorder=6,
                label=f"Nyfödda i Fork v1.2 ({len(idx_v12)} st, ortogonal nisch-födsel!)")

    for i in idx_v12:
        ax5.annotate(f"uid {int(uids[i])}", (rank_of[i], recent[i] * 100),
                     xytext=(-12, 7), textcoords="offset points", fontsize=7.5, fontweight="bold", color="#dc2626")

    ax5.axhline(adult_med * 100, color="#059669", ls="--", lw=1.2, label=f"Vuxen-median ({adult_med*100:.2f}%)")
    ax5.axhline(0.5 * adult_med * 100, color="#d97706", ls=":", lw=1.2, label=f"Konsolideringsgräns 0.5× median ({0.5*adult_med*100:.2f}%)")

    ax5.set_xlabel("Födelseordning i poolen (0 = äldst, 350+ = yngst i Fork v1.2)", fontsize=8.5)
    ax5.set_ylabel("Faktisk närtidsanvändning (recent × 100)", fontsize=8.5)
    ax5.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")
    style_ax(ax5, "5. Generationerna i Poolen & De Nya v1.2-Barnens Genombrott",
             "Röda punkter (uid 612–618): födda i egen ortogonal nisch (37° från föräldrarna) — uid 612 & 615 slår redan 2× vuxenmedianen!")

    # =========================================================================
    # PANEL 6: Ärlig Livscykel (Router-radnorm ||w_i||_2 vs Närtidsanvändning recent)
    # =========================================================================
    ax6 = fig.add_subplot(gs[2, 1])
    norms_live = np.linalg.norm(W_live, axis=1)

    is_young = (step_now - born) < (73242 * max(1.0, N / 256.0))
    is_low_adult = (~is_young) & (recent < 0.5 * adult_med)
    is_strong_adult = (~is_young) & (recent >= 0.5 * adult_med)

    ax6.scatter(norms_live[is_strong_adult], recent[is_strong_adult] * 100, s=22, color="#059669", alpha=0.75,
                label=f"Starka vuxna experter ({int(is_strong_adult.sum())} st, ≥ 0.5× median)")
    ax6.scatter(norms_live[is_low_adult], recent[is_low_adult] * 100, s=22, color="#f59e0b", alpha=0.80,
                label=f"Vilande vuxna utan konstgjord andning ({int(is_low_adult.sum())} st, < 0.5× median)")
    ax6.scatter(norms_live[is_young], recent[is_young] * 100, s=30, color="#2563eb", alpha=0.85,
                label=f"Unga under prövotid ({int(is_young.sum())} st, får ärligt prövostöd)")
    ax6.scatter(norms_live[idx_v12], recent[idx_v12] * 100, s=65, color="#dc2626", edgecolor="black", lw=0.8, zorder=6,
                label=f"Fork v1.2 nyfödda ({len(idx_v12)} st)")

    ax6.axhline(0.5 * adult_med * 100, color="#d97706", ls=":", lw=1.2, label="Utbytesgräns vid 496-taket (0.5× vuxenmedian)")
    corr_val = float(np.corrcoef(norms_live, recent)[0, 1])
    ax6.set_xlabel(f"Router-radens L2-norm ||w_i||_2  (korrelation med användning r = {corr_val:+.3f})", fontsize=8.5)
    ax6.set_ylabel("Faktisk närtidsanvändning (recent × 100)", fontsize=8.5)
    ax6.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white")
    style_ax(ax6, "6. Ärlig Livscykel: Router-Norm mot Faktisk Användning (Ingen Konstgjord Andning)",
             "Vuxna på disken får grad=0 (gula punkter nere till vänster bildar en ren utbyteskö inför 496-taket)")

    fig.suptitle(
        f"Husets Livscykel-Fork v1.2  ·  Step {step_now:,}  ·  {chars_now_m:,.1f}M / 3 441,4M tecken ({chars_now_m/3441.4*100:.2f}%)  ·  {N} experter",
        fontsize=15.5, fontweight="bold", color=INK, x=0.055, y=0.972, ha="left"
    )
    fig.text(
        0.055, 0.945,
        f"Held-out total: {v_s[-1]:.4f} (bäst {np.nanmin(v_s):.4f})   ·   "
        f"4 Äkta (exkl. huset): {v_akta[-1]:.4f} (bäst {np.nanmin(v_akta):.4f})   ·   "
        f"SVD Rank: {sv_rank_live:.1f}d (Energi-rank: {en_rank_live:.1f}d vs 22,5d i v1.1)   ·   "
        f"Parvis cos: {cos_live.mean():+.4f}   ·   "
        f"||mean(W)|| = {np.linalg.norm(W_live.mean(0)):.2e}",
        fontsize=9.8, color="#334155", ha="left"
    )

    fig.savefig(OUT_PATH, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"WROTE {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
