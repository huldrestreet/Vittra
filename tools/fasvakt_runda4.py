#!/usr/bin/env python3
"""
fasvakt_runda4.py — Automatisk fasväxling för Vittra-R4 (Runda 4) på Woody.

Uppdaterad 2026-11-27 (describe-nämnare, @8k-nettohastighet & Fas 3-status):
  * Fas 1 (0 -> ~928,9M, 597 -> 720 exp): --grow-every 7 600 000, k: 1, max_experts: 720,
    wave_p1_voice (birth_recombine: 8, birth_energy_rescale: true, birth_orth_weight: 0.85, orphan: 1).
  * Fas 2 (~928,9M -> 1 412,0M): automatisk övergång inne i train.py så fort 720-taket nåtts
    (at_ceiling=True -> +1/-1 live-utbyten vart 3:e intervall = var 22,8M byte, ~21 utbyten).
  * Fas 3 (1 412,0M = 45% -> 2 352,8M = 75% mjukstopp): denna vakt sätter atomärt k: 0 i config.yaml
    på ett icke-ceiling_turn-intervall, skriver kvitto och avslutar med exit 0 (endast fas3 är default-beväpnad
    så att 75%-analysen / Mellantest-R4a aldrig passeras automatiskt).
  * Fas 4 (2 353,0M -> 800 exp) och Fas 6 (3 608,0M -> 150%) kräver explicit --arm fas4 resp. --arm fas4,fas6.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime

DEFAULT_MANIFEST = "/opt/mini-agi/weights-runda4/manifest.json"
DEFAULT_CONFIG = "/opt/mini-agi/repo/config.yaml"
DEFAULT_LOG = "/opt/mini-agi/fasvakt_runda4.log"
DEFAULT_STATE = "/opt/mini-agi/.fasvakt_runda4_state.json"
DEFAULT_LOCK = "/opt/mini-agi/.fasvakt_runda4.lock"
DEFAULT_DONE = "/opt/mini-agi/fasvakt_runda4.DONE.json"

GROW_EVERY_CHARS = 7_600_000
CEILING_TURN_MOD = 3
CHUNK = 2048
POLL_SECONDS = 60

R4_CORPUS_BYTES = 3_137_116_619   # 100% fryst R4-korpus (19 lanes)
R4_BUDGET_BYTES = 4_705_674_928   # 150% --max-chars i R4
R4_FAS3_STOP_BYTES = 2_352_837_464  # 75% mellantest / Fas 3-slut
NET_BYTES_PER_SEC_8K = 1808.0     # 6.508 M/h mätt över @8192-checkpoints inkl. eval/samples/save

PHASES = [
    ("fas3", 1_412_000_000, {"k": 0}, "Fas 3 Forlangd mellanmognad 45->75% (k=0 vid 720 exp)", True),
    ("fas4", 2_353_000_000,
     {"k": 1, "max_experts": 800, "max_disk_gb": 22.00, "every_chars": 9_800_000,
      "birth_recombine": 4, "birth_orth_weight": 0.30, "birth_energy_rescale": True},
     "Fas 4 Kunskapskoncentrerande fordjupning 720 -> 800 (+80) + auto Fas 5 @ 800", False),
    ("fas6", 3_608_000_000, {"k": 0}, "Fas 6 Slutmognad 115->150% (k=0 vid 800 exp)", False),
]


def make_logger(log_path: str):
    def _log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass
    return _log


def acquire_lock(lock_path: str):
    os.makedirs(os.path.dirname(os.path.abspath(lock_path)), exist_ok=True)
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    fh = os.fdopen(fd, "r+")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        return None
    fh.seek(0)
    fh.truncate()
    fh.write(str(os.getpid()) + "\n")
    fh.flush()
    return fh


def read_manifest(man_path: str) -> dict | None:
    try:
        with open(man_path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def train_pid(weights_match: str = "weights-runda4") -> str | None:
    my_pid = os.getpid()
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True).strip().splitlines()[1:]
    except Exception:
        return None
    for row in out:
        parts = row.strip().split(None, 1)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        cmd = parts[1]
        if pid == my_pid:
            continue
        argv0_base = os.path.basename(cmd.split()[0])
        if not argv0_base.startswith("python"):
            continue
        if "fasvakt_runda4" in cmd:
            continue
        if ("train.py" in cmd or "train_dummy.py" in cmd) and weights_match in cmd:
            return str(pid)
    return None


def split_growth_block(lines: list[str]) -> tuple[int, int, str]:
    start = None
    base_indent = 0
    for i, ln in enumerate(lines):
        if re.match(r"^(\s*)growth:\s*(#.*)?$", ln):
            start = i
            base_indent = len(re.match(r"^(\s*)", ln).group(1))
            break
    if start is None:
        raise RuntimeError("hittar inget 'growth:'-block i config.yaml")
    j = start + 1
    while j < len(lines):
        ln = lines[j]
        if ln.strip() == "":
            j += 1
            continue
        indent = len(re.match(r"^(\s*)", ln).group(1))
        if indent <= base_indent:
            break
        j += 1
    return start + 1, j, " " * (base_indent + 2)


def read_growth(cfg_path: str) -> dict:
    lines = open(cfg_path, encoding="utf-8").read().splitlines()
    s, e, _ = split_growth_block(lines)
    out = {}
    for ln in lines[s:e]:
        m = re.match(r"^\s*([A-Za-z_][\w]*):\s*([^#]*?)\s*(#.*)?$", ln)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def fmt_yaml_val(v: object) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def apply_growth(cfg_path: str, changes: dict[str, object], dry_run: bool, log) -> list[str]:
    raw = open(cfg_path, encoding="utf-8").read()
    lines = raw.splitlines(keepends=True)
    s, e, indent = split_growth_block([l.rstrip("\n") for l in lines])

    applied = []
    seen = set()
    for i in range(s, e):
        m = re.match(r"^(\s*)([A-Za-z_][\w]*):\s*([^#\n]*?)(\s*#.*)?(\n?)$", lines[i])
        if not m:
            continue
        key = m.group(2)
        if key not in changes:
            continue
        old = m.group(3).strip()
        new_s = fmt_yaml_val(changes[key])
        if new_s == old:
            seen.add(key)
            continue
        applied.append(f"{key}: {old} -> {new_s}")
        tail = m.group(4) or ""
        lines[i] = f"{m.group(1)}{key}: {new_s}{tail}{m.group(5)}"
        seen.add(key)

    missing = [k for k in changes if k not in seen]
    if missing:
        insert_at = e
        while insert_at > s and lines[insert_at - 1].strip() == "":
            insert_at -= 1
        for k in missing:
            new_s = fmt_yaml_val(changes[k])
            lines.insert(insert_at, f"{indent}{k}: {new_s}\n")
            applied.append(f"{k}: (saknades) -> {new_s}")
            insert_at += 1

    new_txt = "".join(lines)
    if not applied:
        log("inga ändringar behövs (configen har redan rätt värden)")
        return []

    try:
        import yaml
        parsed = (yaml.safe_load(new_txt) or {}).get("growth", {})
        for k, v in changes.items():
            got = parsed.get(k)
            if isinstance(v, bool):
                ok = bool(got) is v
            elif isinstance(v, float):
                ok = abs(float(got) - v) < 1e-9
            else:
                ok = int(got) == int(v)
            if not ok:
                raise RuntimeError(f"verifiering misslyckades för {k}: fick {got!r}, ville {v!r}")
    except ImportError:
        log("WARN: yaml saknas — hoppar över strukturverifiering")

    if dry_run:
        log("DRY-RUN: skulle skriva " + ", ".join(applied))
        return applied

    backup = f"{cfg_path}.bak-fasvakt-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    with open(backup, "w", encoding="utf-8") as f:
        f.write(raw)
    tmp = cfg_path + ".tmp-fasvakt"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(new_txt)
    os.replace(tmp, cfg_path)
    log(f"SKREV {os.path.basename(cfg_path)} (backup: {os.path.basename(backup)}): " + ", ".join(applied))
    return applied


def load_state(state_path: str) -> dict:
    try:
        with open(state_path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"applied": [], "history": []}


def save_state(state_path: str, st: dict) -> None:
    tmp = state_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2)
    os.replace(tmp, state_path)


def next_turn_info(step: int, grow_every_chars: int) -> tuple[int, bool, int]:
    interval = grow_every_chars // CHUNK
    idx = (step // interval) + 1
    return idx, (idx % CEILING_TURN_MOD == 0), interval - (step % interval)


def describe(man: dict, cfg_path: str, state_path: str, grow_every_chars: int, armed: set[str]) -> str:
    step = int(man.get("step", 0))
    rc = int(man.get("read_chars", 0))
    idx, is_turn, left = next_turn_info(step, grow_every_chars)
    g = read_growth(cfg_path)
    st = load_state(state_path)
    nxt = next((p for p in PHASES if p[0] in armed and p[0] not in st["applied"]), None)
    if nxt:
        remaining = max(0, nxt[1] - rc)
        eta = (f" | nästa: {nxt[0]} vid {nxt[1]/1e6:.0f}M "
               f"({remaining/1e6:.1f}M kvar ~{remaining/NET_BYTES_PER_SEC_8K/3600:.1f} h @6.51M/h)")
    elif "fas4" not in st["applied"]:
        rem_stop = max(0, R4_FAS3_STOP_BYTES - rc)
        eta = (f" | Fas 3 mellanmognad k=0 aktiv -> 75%-stopp vid {R4_FAS3_STOP_BYTES/1e6:.1f}M "
               f"({rem_stop/1e6:.1f}M kvar ~{rem_stop/NET_BYTES_PER_SEC_8K/3600:.1f} h; fas4 kräver --arm fas4)")
    else:
        rem_end = max(0, R4_BUDGET_BYTES - rc)
        eta = (f" | alla beväpnade faser applicerade (Slutmognad k=0 -> 150% vid {R4_BUDGET_BYTES/1e6:.1f}M, "
               f"{rem_end/1e6:.1f}M kvar ~{rem_end/NET_BYTES_PER_SEC_8K/3600:.1f} h)")
    return (f"step {step:,} | {rc/1e6:.2f}M ({rc/R4_CORPUS_BYTES*100:.2f}% av R4 / "
            f"{rc/R4_BUDGET_BYTES*100:.2f}% av 150%) | "
            f"exp {man.get('n_experts')} | k={g.get('k')} max_experts={g.get('max_experts')} | "
            f"nästa intervall #{idx} (ceiling_turn={is_turn}, {left*CHUNK/1e6:.1f}M till)" + eta)


def main() -> int:
    ap = argparse.ArgumentParser(description="Fasväxling för Vittra-R4 (Runda 4 på Woody)")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--state", default=DEFAULT_STATE)
    ap.add_argument("--lock", default=DEFAULT_LOCK)
    ap.add_argument("--log", default=DEFAULT_LOG)
    ap.add_argument("--done", default=DEFAULT_DONE)
    ap.add_argument("--weights-match", default="weights-runda4")
    ap.add_argument("--grow-every-chars", type=int, default=GROW_EVERY_CHARS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--arm", default="", help="kommaseparerade faser att beväpna, t.ex. 'fas4,fas6'")
    args = ap.parse_args()

    log = make_logger(args.log)
    armed = {p[0] for p in PHASES if p[4]}
    extra = [x.strip() for x in (args.arm or "").split(",") if x.strip()]
    unknown = [x for x in extra if x not in {p[0] for p in PHASES}]
    if unknown:
        log(f"FATAL: okänd fas i --arm: {unknown} (giltiga: {[p[0] for p in PHASES]})")
        return 2
    armed |= set(extra)

    if not args.status and not args.dry_run:
        lock = acquire_lock(args.lock)
        if lock is None:
            return 3

    man = read_manifest(args.manifest)
    if man is None:
        log(f"FATAL: kan inte läsa {args.manifest}")
        return 2

    if args.status:
        log("STATUS " + describe(man, args.config, args.state, args.grow_every_chars, armed))
        return 0

    if args.dry_run:
        st = load_state(args.state)
        log("DRY-RUN — ingen fil skrivs. Nuvarande: " + describe(man, args.config, args.state, args.grow_every_chars, armed))
        log(f"BEVÄPNADE FASER: {sorted(armed)}")
        sim_chars = int(man.get("read_chars", 0))
        for name, threshold, changes, desc, _default in PHASES:
            if name in st["applied"]:
                status = "redan applicerad"
            elif name not in armed:
                status = "AVSÄKRAD"
            elif sim_chars >= threshold:
                status = "SKULLE SLÅ OM NU"
            else:
                status = "väntar"
            log(f"  {name:5s} @ {threshold/1e6:7.0f}M  {desc:62s} -> {changes}  [{status}]")
            sim_chars = max(sim_chars, threshold)
        return 0

    st = load_state(args.state)
    log(f"=== fasvakt_runda4 startad (PID {os.getpid()}, armed={sorted(armed)}) ===")
    while True:
        try:
            man = read_manifest(args.manifest)
            if man is None:
                time.sleep(POLL_SECONDS)
                continue
            rc = int(man.get("read_chars", 0))
            step = int(man.get("step", 0))
            idx, is_turn, left = next_turn_info(step, args.grow_every_chars)

            pending = next((p for p in PHASES if p[0] in armed and p[0] not in st["applied"] and rc >= p[1]), None)
            if pending is None:
                remaining_armed = [p[0] for p in PHASES if p[0] in armed and p[0] not in st["applied"]]
                if not remaining_armed:
                    log(f"Alla beväpnade faser är applicerade ({sorted(armed)}). Avslutar (exit 0).")
                    return 0
                if int(time.time()) % 3600 < POLL_SECONDS:
                    log("STATUS " + describe(man, args.config, args.state, args.grow_every_chars, armed)
                        + f" | väntar på: {remaining_armed}")
                if args.once:
                    return 0
                time.sleep(POLL_SECONDS)
                continue

            name, threshold, changes, desc, _default = pending
            if is_turn:
                log(f"{name} nådd ({rc/1e6:.1f}M) men intervall #{idx} är ceiling_turn "
                    f"(%{CEILING_TURN_MOD}==0). Väntar {left*CHUNK/1e6:.1f}M till nästa mellansteg.")
                if args.once:
                    return 0
                time.sleep(POLL_SECONDS)
                continue

            pid = train_pid(args.weights_match)
            if pid is None:
                log(f"{name} nådd men ingen train.py ({args.weights_match}) lever — fail-closed, rör ej configen.")
                if args.once:
                    return 0
                time.sleep(POLL_SECONDS)
                continue

            applied = apply_growth(args.config, changes, dry_run=False, log=log)
            st["applied"].append(name)
            st["history"].append({
                "phase": name, "chars": rc, "step": step, "pid": pid,
                "changes": changes, "applied": applied,
                "at": datetime.now().isoformat(timespec="seconds"),
            })
            save_state(args.state, st)
            log(f"FAS AKTIV: {name} — {desc} | step {step:,} | {rc:,} tecken | PID {pid}")
            try:
                with open(args.done, "w", encoding="utf-8") as fh:
                    json.dump(st["history"][-1], fh, indent=2)
            except Exception as e:
                log(f"WARN: kunde inte skriva kvittofil: {e}")
            if args.once:
                return 0
        except Exception as e:
            log(f"WARN i vakt-loop: {e}")
            if args.once:
                return 1
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    sys.exit(main())
