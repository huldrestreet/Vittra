#!/usr/bin/env python3
"""aterstall_clval.py — återställ en lanes cl_val från en backup.

Bakgrund: `intagsgrind.py --apply` skriver om cl_val till `shard-NNNNN.txt`-format
även när lanen använder en-fil-per-dokument (`NNNNN.txt`). Det tappade 7 av 15
held-out-dokument i `en-stories-r4` 2026-11-17.

Körningen tar bort filer som finns i cl_val men inte i backupen (exakt lista,
aldrig glob) och kopierar tillbaka backupens filer. Verifierar antal före/efter.

Kör som lane-ägaren:
    sudo -u saga python3 tools/aterstall_clval.py \
        --cl-val staging/en-stories-r4/cl_val \
        --backup staging/_backup_pre_intag_20261117_215914/en-stories-r4/cl_val \
        --apply
"""
import argparse
import os
import shutil
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cl-val", required=True)
    ap.add_argument("--backup", required=True)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    if not os.path.isdir(a.cl_val) or not os.path.isdir(a.backup):
        print("FEL: katalog saknas")
        return 1

    bak = set(os.listdir(a.backup))
    nu = set(os.listdir(a.cl_val))
    extra = sorted(nu - bak)
    saknas = sorted(bak - nu)

    print("backup: %d filer | nuvarande: %d filer" % (len(bak), len(nu)))
    print("extra (tas bort): %d %s" % (len(extra), extra[:6]))
    print("saknas (återställs): %d %s" % (len(saknas), saknas[:6]))

    if not a.apply:
        print("(dry-run)")
        return 0

    bort = 0
    for f in extra:
        p = os.path.join(a.cl_val, f)
        if os.path.isfile(p) and not os.path.islink(p):
            os.remove(p)
            bort += 1
    tillbaka = 0
    for f in sorted(bak):
        src = os.path.join(a.backup, f)
        dst = os.path.join(a.cl_val, f)
        if os.path.isfile(src):
            try:
                shutil.copy2(src, dst)
                tillbaka += 1
            except shutil.SameFileError:
                pass
    efter = len(os.listdir(a.cl_val))
    print("borttagna: %d | återställda: %d | efter: %d (förväntat %d)" % (bort, tillbaka, efter, len(bak)))
    return 0 if efter == len(bak) else 2


if __name__ == "__main__":
    sys.exit(main())
