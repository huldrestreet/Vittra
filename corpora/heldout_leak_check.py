#!/usr/bin/env python3
"""Läckagekontroll: läcker held-out-filer in i träningsdatan?

Körs mot labben (default) eller lokalt med --local:

    /workspace/.venv/bin/python heldout_leak_check.py                 # via paramiko mot labben
    /workspace/.venv/bin/python heldout_leak_check.py --local /sökväg/till/mini-AGI

Jämför sha256 för varje fil i <root>/data/cl_val/<domän>/ mot alla filer under
<root>/data/fas1 — storlek används som förfilter så bara kandidater hashas.
Skriver ett `n/N` per domän och listar de läckta filerna.

Read-only. Ingen tränarstart, ingen skrivning på fjärrmaskinen utöver det
 temporära skriptet i hemkatalogen (som tas bort efteråt).
"""
import hashlib
import os
import sys

ENV = ".env"
HOST, USER = "<LAB_HOST>", "mimir"
DEFAULT_ROOT = "~/mini-AGI"


CORE = r'''
import hashlib, os, sys, glob

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def check(root):
    val, valdom = {}, {}
    for dom in sorted(os.listdir(os.path.join(root, 'data/cl_val'))):
        d = os.path.join(root, 'data/cl_val', dom)
        if not os.path.isdir(d):
            continue
        valdom[dom] = 0
        for p in glob.glob(os.path.join(d, '*')):
            if os.path.isfile(p):
                val[sha(p)] = (dom, os.path.basename(p), os.path.getsize(p))
                valdom[dom] += 1
    sizes = {v[2] for v in val.values()}
    hits = {}
    n = 0
    for r, _, files in os.walk(os.path.join(root, 'data/fas1')):
        for fn in files:
            p = os.path.join(r, fn)
            n += 1
            try:
                if os.path.getsize(p) in sizes:
                    h = sha(p)
                    if h in val:
                        hits.setdefault(val[h][0], []).append((p, val[h][1]))
            except OSError:
                pass
    print('held-out-filer: %d i %d domäner' % (len(val), len(valdom)))
    print('träningsfiler : %d' % n)
    total_leak = 0
    for dom in sorted(valdom):
        lst = hits.get(dom, [])
        total_leak += len(lst)
        flag = 'LÄCKER' if lst else 'ren'
        print('%-16s %d/%d  %s' % (dom, len(lst), valdom[dom], flag))
        for p, name in lst[:5]:
            print('    ', p)
    print('SUMMA läckta: %d' % total_leak)
    return 1 if total_leak else 0

sys.exit(check(sys.argv[1]))
'''


def password():
    for line in open(ENV, encoding="utf-8"):
        if line.startswith("SSH_PASSWORD="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    sys.exit("SSH_PASSWORD saknas i .env")


def main():
    if "--local" in sys.argv:
        root = sys.argv[sys.argv.index("--local") + 1]
        exec(compile(CORE.replace("sys.argv[1]", repr(root)), "<core>", "exec"))
        return
    import paramiko
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, username=USER, password=password(), timeout=20)
    remote_path = "~/heldout_leak_check_core.py"
    sftp = c.open_sftp()
    with sftp.file(os.path.expanduser(remote_path), "w") as f:
        f.write(CORE)
    sftp.close()
    root = os.path.expanduser(DEFAULT_ROOT).replace(os.path.expanduser("~"), "/home/%s" % USER)
    _, so, se = c.exec_command("python3 %s %s" % (remote_path, root), timeout=900)
    print(so.read().decode())
    err = se.read().decode()
    if err.strip():
        print("--- STDERR ---\n" + err[:800])
    c.exec_command("rm -f %s" % remote_path)
    c.close()


if __name__ == "__main__":
    main()
