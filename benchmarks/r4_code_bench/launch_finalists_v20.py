#!/usr/bin/env python3
"""Fristående daemon-launcher för run_r4_finalists_v20.py på Labbet (start_new_session=True)."""
import subprocess

BASE = "/home/tomtom/r4_code_bench"
PY = "/home/tomtom/labb-venv/bin/python"
lf = open(f"{BASE}/stageF_finalists_stdout.log", "a")
p = subprocess.Popen(
    [PY, "-u", f"{BASE}/run_r4_finalists_v20.py"],
    cwd=BASE,
    stdin=subprocess.DEVNULL,
    stdout=lf,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
print(f"LAUNCHED_FINALISTS_PID={p.pid}")
