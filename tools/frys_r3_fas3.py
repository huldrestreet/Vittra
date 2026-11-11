#!/usr/bin/env python3
"""
frys_r3_fas3.py — Frys Runda 3 vid Fas 3-slutet (1 500M tecken) som ny benchmark-baslinje.

BAKGRUND (Toms beslut 2026-11-11): efter Fas 3 stoppar vi träningen och fryser hela
Runda 3-paketet. Den frysta punkten blir den nya baslinjen för (a) Fas 3b-testerna inför
Fas 4 och (b) de sista testerna inför Runda 4 — så att sluttesterna körs på nyare data
(552 mogna experter) i stället för på R2-slutvikterna (base_weights_1961k_481).

STOPPUNKT: 1 500M tecken (medveten marginal före den planerade Fas 3-gränsen 1 517M).

VAD SOM FRYSES: hela weights-katalogen (core, routers, optim, manifest OCH experts/),
config.yaml, samples.txt, dashboard/progress-bilder, kod (train.py + minagi/),
SHA256SUMS.txt samt FROZEN-R3-FAS3.md. Katalogen görs skrivskyddad (chmod -R a-w).

SÄKERHET:
  * Vägrar köra om en train.py-process lever (man får aldrig kopiera en levande katalog).
  * Vägrar om read_chars < --min-chars (1500M) utan --force.
  * Torrkörning (--dry-run) visar bara plan, storlek och mål – rör inget.
  * Efter kopian: expertantal + sha256 på manifest och 5 slumpade expertfiler jämförs
    mot källan. Avvikelse => exit 1 och katalogen lämnas INTE skrivskyddad.

NÄSTA STEG EFTER FRYS (skrivs ut av skriptet):
  1. kopiera till Labb som base_weights_r3fas3_552
  2. kopiera till valvet /vault/03-System/Backups/runda3-fas3-<step>/
  3. kör matchade kontroller s1_arm0 (3k) + s2_arm0 (18k) på den frysta basen
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
from datetime import datetime

DEFAULT_SOURCE = "/opt/mini-agi/weights-runda3"
DEFAULT_REPO = "/opt/mini-agi/repo"
ARCHIVE_ROOT = "/opt/mini-agi"
STOP_CHARS = 1_500_000_000
HARD_CEILING_CHARS = 1_520_000_000  # sanity: vi ska inte råka frysa mitt i Fas 4


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: str, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def train_alive() -> str | None:
    try:
        out = subprocess.check_output(["pgrep", "-af", r"train\.py"], text=True).strip().splitlines()
    except Exception:
        return None
    for row in out:
        if "weights-runda3" in row:
            return row
    return None


def dir_size(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def copy_tree(src: str, dst: str) -> None:
    if shutil.which("rsync"):
        subprocess.run(["rsync", "-a", "--delete", src.rstrip("/") + "/", dst.rstrip("/") + "/"], check=True)
    else:
        log("rsync saknas — använder shutil.copytree")
        shutil.copytree(src, dst, dirs_exist_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Frys Runda 3 vid Fas 3-slutet")
    ap.add_argument("--source", default=DEFAULT_SOURCE)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--dest", default=None, help="målkatalog (default: /opt/mini-agi/archive-runda3-fas3-<step>)")
    ap.add_argument("--min-chars", type=int, default=STOP_CHARS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="tillåt frys före --min-chars / utan stoppad process")
    args = ap.parse_args()

    man_path = os.path.join(args.source, "manifest.json")
    if not os.path.exists(man_path):
        log(f"FATAL: hittar inget manifest i {args.source}")
        return 2
    man = json.load(open(man_path))
    step = int(man.get("step", 0))
    rc = int(man.get("read_chars", 0))
    n_exp = int(man.get("n_experts", 0))
    val = man.get("val")

    log(f"KÄLLA: {args.source} | step {step:,} | {rc/1e6:.2f}M tecken | {n_exp} experter | val {val}")

    if rc < args.min_chars and not args.force:
        log(f"FATAL: {rc/1e6:.2f}M < min-chars {args.min_chars/1e6:.0f}M — fryser inte (använd --force om det är avsiktligt).")
        return 2
    if rc > HARD_CEILING_CHARS and not args.force:
        log(f"FATAL: {rc/1e6:.2f}M ligger över sanity-taket {HARD_CEILING_CHARS/1e6:.0f}M "
            f"(Fas 4 kan ha börjat). Kontrollera innan frys.")
        return 2

    alive = train_alive()
    if alive and not args.force:
        log("FATAL: en train.py (weights-runda3) lever fortfarande — stoppa den rent först (SIGINT):")
        log("       " + alive)
        return 2

    experts_dir = os.path.join(args.source, "experts")
    on_disk = len(os.listdir(experts_dir)) if os.path.isdir(experts_dir) else 0
    if on_disk != n_exp and not args.force:
        log(f"FATAL: {on_disk} expertfiler på disk men manifestet säger {n_exp}.")
        return 2

    size = dir_size(args.source)
    dest = args.dest or os.path.join(ARCHIVE_ROOT, f"archive-runda3-fas3-{step}")
    log(f"MÅL: {dest} | källa {size/1e9:.2f} GB | {on_disk} experter")

    if args.dry_run:
        log("DRY-RUN — plan:")
        log(f"  1. kopiera {args.source}/ -> {dest}/weights/  ({size/1e9:.2f} GB)")
        for f in ("config.yaml",):
            log(f"  2. kopiera {args.repo}/{f}")
        log(f"  3. kopiera samples.txt, dashboard.png, training_progress.png från {args.repo}/runs/")
        log("  4. kopiera kod: train.py + minagi/")
        log("  5. SHA256SUMS.txt för varje fil + FROZEN-R3-FAS3.md")
        log("  6. verifiera expertantal + sha256 (manifest + 5 slumpade experter)")
        log("  7. chmod -R a-w")
        log("  Därefter: kopiera till Labb (base_weights_r3fas3_552) och valvet, kör matchade kontroller.")
        return 0

    if os.path.exists(dest):
        log(f"FATAL: {dest} finns redan. Flytta undan eller använd ett annat --dest.")
        return 2
    os.makedirs(dest, exist_ok=False)

    # 1. Vikterna (inkl. experts/)
    log("Kopierar vikter (inkl. experts/) …")
    copy_tree(args.source, os.path.join(dest, "weights"))

    # 2. Konfig + kurvor/samples
    for f in ("config.yaml",):
        src = os.path.join(args.repo, f)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dest, f))
    for f in ("samples.txt", "dashboard.png", "training_progress.png"):
        src = os.path.join(args.repo, "runs", f)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dest, f))

    # 3. Kod
    shutil.copy2(os.path.join(args.repo, "train.py"), os.path.join(dest, "train.py"))
    if os.path.isdir(os.path.join(args.repo, "minagi")):
        shutil.copytree(os.path.join(args.repo, "minagi"), os.path.join(dest, "minagi"),
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), dirs_exist_ok=True)

    # 4. Verifiering: expertantal + sha256 på manifest och 5 slumpade experter
    log("Verifierar kopia …")
    dst_exp = os.path.join(dest, "weights", "experts")
    dst_count = len(os.listdir(dst_exp)) if os.path.isdir(dst_exp) else 0
    if dst_count != on_disk:
        log(f"FATAL: kopia har {dst_count} expertfiler, källan {on_disk}. Lämnar katalogen skrivbar för felsökning.")
        return 1
    checks = [("manifest.json", "weights/manifest.json")]
    names = sorted(os.listdir(experts_dir))
    for nm in random.sample(names, min(5, len(names))):
        checks.append((f"experts/{nm}", f"weights/experts/{nm}"))
    for rel_src, rel_dst in checks:
        a = sha256_file(os.path.join(args.source, rel_src))
        b = sha256_file(os.path.join(dest, rel_dst))
        if a != b:
            log(f"FATAL: sha256 avviker för {rel_src} ({a[:12]} vs {b[:12]}).")
            return 1
    log(f"OK: {dst_count} experter, manifest + {len(checks)-1} slumpade experter hash-identiska.")

    # 5. SHA256SUMS + FROZEN-dokument
    sums = []
    for root, _dirs, files in os.walk(dest):
        for f in sorted(files):
            p = os.path.join(root, f)
            rel = os.path.relpath(p, dest)
            if rel == "SHA256SUMS.txt":
                continue
            sums.append(f"{sha256_file(p)}  {rel}")
    with open(os.path.join(dest, "SHA256SUMS.txt"), "w") as fh:
        fh.write("\n".join(sorted(sums)) + "\n")

    tel = man.get("telemetry", {})
    uids = tel.get("uid", [])
    frozen_md = f"""---
title: "FROZEN — Runda 3 vid Fas 3-slutet ({step:,})"
created: {datetime.now().strftime('%Y-%m-%d')}
typ: fryst-checkpoint
tags: [mini-agi, runda3, fas3, fryst, baslinje]
---

# 🧊 FROZEN — Runda 3, Fas 3-slutet

**Fryst:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**Källa:** `{args.source}`
**Stoppunkt:** `{rc:,}` tecken (`{rc/1e6:.2f}M`) — medveten marginal före Fas 3-gränsen `1 517M` (Toms beslut 2026-11-11)

## Nyckeltal vid frysen

- `step`: **{step:,}**
- `read_chars`: **{rc:,}** (`{rc/1e6:.2f}M`, `{rc/3033271019*100:.2f}%` av R3-planen)
- `n_experts`: **{n_exp}**
- `val` (manifest): **{val}**
- uid-spann: `{min(uids) if uids else '?'}..{max(uids) if uids else '?'}`
- Paketstorlek: **{size/1e9:.2f} GB** (vikter inkl. `experts/`)

## Innehåll

`weights/` (core, routers, optim, manifest, experts/), `config.yaml`, `samples.txt`,
`dashboard.png`, `training_progress.png`, `train.py`, `minagi/`, `SHA256SUMS.txt`.

## Användning

Den här punkten är **ny baslinje** för Fas 3b-testerna inför Fas 4 och för de sista
testerna inför Runda 4. Siffror från tidigare baslinje (`base_weights_1961k_481`) får
**inte** blandas med resultat mätta här — kör matchade kontroller (`s1_arm0` 3k,
`s2_arm0` 18k) först.

Katalogen är skrivskyddad (`chmod -R a-w`). Återställning: montera/kopiera tillbaka
`weights/` och peka `--weights` mot den.
"""
    with open(os.path.join(dest, "FROZEN-R3-FAS3.md"), "w") as fh:
        fh.write(frozen_md)

    # 6. Skrivskydda (efter att alla filer är skrivna)
    for root, dirs, files in os.walk(dest):
        for f in files:
            os.chmod(os.path.join(root, f), 0o444)
        for d in dirs:
            os.chmod(os.path.join(root, d), 0o555)
    os.chmod(dest, 0o555)

    log(f"✅ FRYSEN KLAR: {dest}")
    log("Nästa steg:")
    log(f"  1) kopiera till Labb:  rsync -a {dest}/ labb:/opt/mini-agi/r4_code_bench/base_weights_r3fas3_552/")
    log(f"  2) kopiera till valvet: rsync -a {dest}/ /vault/03-System/Backups/runda3-fas3-{step}/")
    log("  3) kör matchade kontroller s1_arm0 (3 000) + s2_arm0 (18 000) på den frysta basen")
    return 0


if __name__ == "__main__":
    sys.exit(main())
