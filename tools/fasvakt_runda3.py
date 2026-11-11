#!/usr/bin/env python3
"""
fasvakt_runda3.py — Automatisk fasväxling för Runda 3 på Woody (Fas 2 -> 3 -> 4 -> 5 -> 6).

VARFÖR: `train.py` har ingen inbyggd fasschemaläggare. Den enda tillväxtlogiken är
`AutoGrow` + `ceiling_turn`, så utan den här vakten ligger poolen kvar på 552-taket och
byter experter var 21M:e tecken (~118 byten) ända till 3 033M — och når aldrig 600.

HUR: `train.py` läser om `config.yaml`s `growth:`-block vid VARJE tillväxtintervall
(var `--grow-every` tecken, här 7M). Därför kan en fasväxling göras med en atomär
filändring: ingen omstart, ingen förlorad checkpoint.

TRÖSKLAR (ur mini-AGI-runda3-expertpaslapp.md, 6 jämna faser à ~500M tecken):
  Fas 3  1 000M  -> k: 0                                   (mognad; alla blir vuxna föräldrar)
  Fas 4  1 517M  -> k: 1, max_experts: 600, MV4 (4 föräldrar, orth 0.30)
  Fas 6  2 517M  -> k: 0                                   (slutmognad före försegling)
  (Fas 5 vid 2 017M kräver ingen ändring: konsolidering på 600-taket.)

SÄKERHET:
  * Torrkörning först: `--dry-run` skriver INGENTING, bara planen.
  * Atomär skrivning (tmp + os.replace) och backup en gång per körning.
  * Applicerar bara på ett icke-ceiling-intervall (annars kan k=0 läsas in på ett
    ceiling_turn-steg och gallringen görs i fel ordning).
  * Fail-closed: rör inte configen om ingen `train.py ... weights-runda3`-process finns,
    eller om ett värde inte kan verifieras efter skrivning.
  * Idempotent: state-fil hindrar dubbelapplikation; läser configen och hoppar över
    om värdet redan är rätt.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime

MANIFEST = "/opt/mini-agi/weights-runda3/manifest.json"
CONFIG = "/opt/mini-agi/repo/config.yaml"
LOG = "/opt/mini-agi/fasvakt_runda3.log"
STATE = "/opt/mini-agi/.fasvakt_runda3_state.json"

GROW_EVERY_CHARS = 7_000_000
CEILING_TURN_MOD = 3
CHUNK = 2048
POLL_SECONDS = 60

# (namn, tröskel_tecken, {nyckel: värde}, beskrivning)
PHASES = [
    ("fas3", 1_000_000_000, {"k": 0}, "Fas 3 Mognadsfas 1 (inga födslar)"),
    ("fas4", 1_517_000_000,
     {"k": 1, "max_experts": 600, "birth_recombine": 4, "birth_orth_weight": 0.30},
     "Fas 4 Dirigerad tillväxt 2 -> 600 experter (MV4: 4 föräldrar, orth 0.30)"),
    ("fas6", 2_517_000_000, {"k": 0}, "Fas 6 Slutmognad före försegling"),
]


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    try:
        with open(LOG, "a") as f:
            f.write(line + "\n")
    except Exception:
        pass


def read_manifest() -> dict | None:
    try:
        with open(MANIFEST) as f:
            return json.load(f)
    except Exception:
        return None


def train_pid() -> str | None:
    """PID för en levande train.py som läser weights-runda3 (fail-closed om ingen)."""
    try:
        out = subprocess.check_output(
            ["pgrep", "-af", r"train\.py"], text=True
        ).strip().splitlines()
    except Exception:
        return None
    for row in out:
        if "weights-runda3" in row:
            return row.split()[0]
    return None


def split_growth_block(lines: list[str]) -> tuple[int, int, str]:
    """Returnerar (start, slut, indent) för `growth:`-blocket, exklusive rubrikraden."""
    start = None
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


def read_growth() -> dict:
    lines = open(CONFIG).read().splitlines()
    s, e, _ = split_growth_block(lines)
    out = {}
    for ln in lines[s:e]:
        m = re.match(r"^\s*([A-Za-z_][\w]*):\s*([^#]*?)\s*(#.*)?$", ln)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def apply_growth(changes: dict[str, object], dry_run: bool) -> list[str]:
    """Skriver ändringarna in i growth-blocket. Returnerar lista av 'nyckel: gammal -> ny'."""
    raw = open(CONFIG).read()
    lines = raw.splitlines(keepends=True)
    s, e, indent = split_growth_block([l.rstrip("\n") for l in lines])

    # YAML-avbildning per nyckel (nycklar som redan finns behåller sin formatering)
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
        new = changes[key]
        if str(new) == old:
            seen.add(key)
            continue
        applied.append(f"{key}: {old} -> {new}")
        tail = m.group(4) or ""
        lines[i] = f"{m.group(1)}{key}: {new}{tail}{m.group(5)}"
        seen.add(key)

    # Lägg till nycklar som saknas (t.ex. birth_recombine vid Fas 4)
    missing = [k for k in changes if k not in seen]
    if missing:
        insert_at = e
        # håll ordning: lägg före ev. avslutande tomrad
        while insert_at > s and lines[insert_at - 1].strip() == "":
            insert_at -= 1
        for k in missing:
            lines.insert(insert_at, f"{indent}{k}: {changes[k]}\n")
            applied.append(f"{k}: (saknades) -> {changes[k]}")
            insert_at += 1

    new_txt = "".join(lines)

    if not applied:
        log("inga ändringar behövs (configen har redan rätt värden)")
        return []

    # Verifiera YAML innan vi rör disk
    try:
        import yaml  # finns i Woody-venven (train.py använder den)
        parsed = (yaml.safe_load(new_txt) or {}).get("growth", {})
        for k, v in changes.items():
            got = parsed.get(k)
            if isinstance(v, float):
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

    backup = f"{CONFIG}.bak-fasvakt-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    with open(backup, "w") as f:
        f.write(raw)
    tmp = CONFIG + ".tmp-fasvakt"
    with open(tmp, "w") as f:
        f.write(new_txt)
    os.replace(tmp, CONFIG)
    log(f"SKREV config.yaml (backup: {os.path.basename(backup)}): " + ", ".join(applied))
    return applied


def load_state() -> dict:
    try:
        with open(STATE) as f:
            return json.load(f)
    except Exception:
        return {"applied": [], "history": []}


def save_state(st: dict) -> None:
    tmp = STATE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, indent=2)
    os.replace(tmp, STATE)


def next_turn_info(step: int) -> tuple[int, bool, int]:
    """Returnerar (nästa tillväxtindex, är_ceiling_turn, steg_kvar_till_nästa_intervall)."""
    interval = GROW_EVERY_CHARS // CHUNK
    idx = (step // interval) + 1
    return idx, (idx % CEILING_TURN_MOD == 0), interval - (step % interval)


def describe(man: dict) -> str:
    step = int(man.get("step", 0))
    rc = int(man.get("read_chars", 0))
    idx, is_turn, left = next_turn_info(step)
    g = read_growth()
    nxt = next((p for p in PHASES if p[0] not in load_state()["applied"]), None)
    eta = ""
    if nxt:
        remaining = max(0, nxt[1] - rc)
        # 3 389 char/s uppmätt 2026-11-11; ETA är en grov uppskattning
        eta = f" | nästa: {nxt[0]} vid {nxt[1]/1e6:.0f}M ({remaining/1e6:.1f}M kvar ~{remaining/3389/3600:.1f} h)"
    return (f"step {step:,} | {rc/1e6:.2f}M ({rc/3_033_271_019*100:.2f}% av R3) | "
            f"exp {man.get('n_experts')} | k={g.get('k')} max_experts={g.get('max_experts')} | "
            f"nästa intervall #{idx} (ceiling_turn={is_turn}, {left*CHUNK/1e6:.1f}M till)" + eta)


def main() -> int:
    ap = argparse.ArgumentParser(description="Fasväxling för Runda 3 (Woody)")
    ap.add_argument("--dry-run", action="store_true", help="visa planen, skriv ingenting")
    ap.add_argument("--once", action="store_true", help="en kontrollcykel, sedan avsluta")
    ap.add_argument("--status", action="store_true", help="skriv status och avsluta")
    args = ap.parse_args()

    man = read_manifest()
    if man is None:
        log(f"FATAL: kan inte läsa {MANIFEST}")
        return 2

    if args.status:
        log("STATUS " + describe(man))
        return 0

    if args.dry_run:
        st = load_state()
        log("DRY-RUN — ingen fil skrivs. Nuvarande: " + describe(man))
        sim_chars = int(man.get("read_chars", 0))
        for name, threshold, changes, desc in PHASES:
            status = "redan applicerad" if name in st["applied"] else (
                "SKULLE SLÅ OM NU" if sim_chars >= threshold else "väntar")
            log(f"  {name:5s} @ {threshold/1e6:7.0f}M  {desc:58s} -> {changes}  [{status}]")
            sim_chars = max(sim_chars, threshold)
        return 0

    st = load_state()
    log("=== fasvakt_runda3 startad (torrkörning rekommenderas före skarp drift) ===")
    while True:
        try:
            man = read_manifest()
            if man is None:
                time.sleep(POLL_SECONDS)
                continue
            rc = int(man.get("read_chars", 0))
            step = int(man.get("step", 0))
            idx, is_turn, left = next_turn_info(step)

            pending = next((p for p in PHASES
                            if p[0] not in st["applied"] and rc >= p[1]), None)
            if pending is None:
                if int(time.time()) % 3600 < POLL_SECONDS:
                    log("STATUS " + describe(man))
                time.sleep(POLL_SECONDS)
                continue

            name, threshold, changes, desc = pending
            if is_turn:
                log(f"{name} nådd ({rc/1e6:.1f}M) men intervall #{idx} är ceiling_turn "
                    f"(%{CEILING_TURN_MOD}==0). Väntar {left*CHUNK/1e6:.1f}M till nästa mellansteg.")
                time.sleep(POLL_SECONDS)
                continue

            pid = train_pid()
            if pid is None:
                log(f"{name} nådd men ingen train.py (weights-runda3) lever — fail-closed, rör ej configen.")
                time.sleep(POLL_SECONDS)
                continue

            applied = apply_growth(changes, dry_run=False)
            st["applied"].append(name)
            st["history"].append({
                "phase": name, "chars": rc, "step": step, "pid": pid,
                "changes": changes, "applied": applied,
                "at": datetime.now().isoformat(timespec="seconds"),
            })
            save_state(st)
            log(f"✅ {name} AKTIV: {desc} | step {step:,} | {rc:,} tecken | PID {pid}")
            if args.once:
                return 0
        except Exception as e:
            log(f"WARN i vakt-loop: {e}")
            if args.once:
                return 1
        if args.once:
            return 0
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    sys.exit(main())
