#!/usr/bin/env python3
"""
check_public_hygiene.py — Verify that the husets-mini-agi repository is 100% free of:
  1. Internal RFC1918 IPv4 addresses (192.168.*.*, 172.17.*.*) or host shorthand (.125, .199)
  2. Local user home paths, agent profile paths, or private Obsidian vault paths
     (/home/tomtom, /opt/data/profiles, /opt/data/mini-agi-referensrepon, /vault/00-Varelser, /vault/01-Projekt, etc.)
  3. Credentials, API keys, or askpass references
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PATTERNS = [
    ("Internal IP (192.168.x.x)", re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b")),
    ("Internal IP (172.17.x.x)", re.compile(r"\b172\.17\.\d{1,3}\.\d{1,3}\b")),
    ("Host octet shorthand (labb/woody .125/.199)", re.compile(r"(?i)\b(labb|woody)\s+\.(125|199)\b")),
    ("Local host username (tomtom)", re.compile(r"\btomtom\b")),
    ("Local host path (/home/tomtom)", re.compile(r"/home/tomtom\b")),
    ("Internal profile/ref path (/opt/data/profiles or mini-agi-referensrepon)", re.compile(r"/opt/data/(profiles|mini-agi-referensrepon)\b")),
    ("Private vault path (/vault/0x-...)", re.compile(r"/vault/0[0-9]-[A-Za-z_]+")),
    ("Credential / askpass ref", re.compile(r"(SUDO_PASSWORD|SSH_PASSWORD|API_SERVER_KEY|askpass|sk-[a-zA-Z0-9]{20,})")),
]

SKIP_DIRS = {".git", "__pycache__", "assets", ".venv", "venv"}
BINARY_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".npz", ".pt", ".bin", ".pyc"}


def scan(sanitize=False):
    findings = []
    scanned = 0
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in sorted(filenames):
            ext = os.path.splitext(fn)[1].lower()
            if ext in BINARY_EXT:
                continue
            fpath = os.path.join(dirpath, fn)
            rel = os.path.relpath(fpath, ROOT)
            if rel.endswith("tools/check_public_hygiene.py"):
                continue
            try:
                txt = open(fpath, encoding="utf-8").read()
            except Exception:
                continue
            scanned += 1
            if sanitize:
                new_txt = txt
                new_txt = re.sub(r"/home/tomtom/labb-venv/bin/python", "python3", new_txt)
                new_txt = re.sub(r"/home/tomtom/", "/opt/mini-agi/", new_txt)
                new_txt = re.sub(r"\b192\.168\.50\.125\b", "<LAB_HOST>", new_txt)
                new_txt = re.sub(r"\b192\.168\.50\.199\b", "<WOODY_HOST>", new_txt)
                if new_txt != txt:
                    open(fpath, "w", encoding="utf-8").write(new_txt)
                    txt = new_txt
            for label, pat in PATTERNS:
                for m in pat.finditer(txt):
                    line_no = txt[:m.start()].count("\n") + 1
                    findings.append((rel, line_no, label, m.group(0)))
    return scanned, findings


if __name__ == "__main__":
    do_fix = "--sanitize" in sys.argv
    scanned, findings = scan(sanitize=do_fix)
    if findings:
        print(f"FAIL: {len(findings)} hygiene findings across {scanned} text files:")
        for rel, ln, lbl, match in findings:
            print(f"  {rel}:{ln} [{lbl}] -> {match}")
        sys.exit(1)
    print(f"PASS: {scanned} text files scanned — 0 private paths, 0 internal IPs, 0 secrets.")
