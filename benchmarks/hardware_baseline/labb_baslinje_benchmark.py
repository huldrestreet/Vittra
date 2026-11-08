#!/usr/bin/env python3
"""Reproducerbar hårdvaru- och träningsbaslinje för mini-AGI-labbet (<LAB_HOST>).

Utför en strikt read-only baslinjemätning i tre lager:
  1. Långtidsstatistik ur loggar (steady-state checkpoints exkl. kallstart #1)
  2. Fönster A (60,0 s ostörd telemetri under ren läsning: CPU, RAM, Process-I/O, Diskstats, GPU, Temp)
  3. Fönster B (60,0 s py-spy @ 20 Hz + 20 st py-spy dump för verifiering av C++ autograd-tråden)

Säkerställer före och efter Fönster A & B att ingen checkpoint/held-out-eval skedde under
mätfönstret (jämför mtime och step i weights-fas1/manifest.json).

Körning:
  /workspace/.venv/bin/python /opt/data/profiles/personlig/skills/remote-lab-server-ops/scripts/labb_baslinje_benchmark.py --out /vault/01-Projekt/personliga/baslinje-data-2026-10-27.json
"""
import argparse
import datetime
import json
import math
import os
import re
import statistics
import sys
import time

try:
    import paramiko
except ImportError:
    sys.exit("paramiko saknas — kör med /workspace/.venv/bin/python")

HOST = "<LAB_HOST>"
USER = "mimir"
ENV_PATH = ".env"


def get_password():
    for line in open(ENV_PATH, encoding="utf-8"):
        if line.startswith("SSH_PASSWORD="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    sys.exit("SSH_PASSWORD saknas i .env")


def stats_summary(vals):
    if not vals:
        return {}
    s = sorted(vals)
    n = len(s)
    p10 = s[int(0.10 * (n - 1))]
    p90 = s[int(0.90 * (n - 1))]
    return {
        "n": n,
        "mean": round(statistics.mean(s), 4),
        "median": round(statistics.median(s), 4),
        "stdev": round(statistics.pstdev(s), 4) if n > 1 else 0.0,
        "min": round(s[0], 4),
        "p10": round(p10, 4),
        "p90": round(p90, 4),
        "max": round(s[-1], 4),
    }


REMOTE_PROBE = r'''#!/usr/bin/env python3
import glob, json, os, re, subprocess, sys, time

def sh(cmd, timeout=120):
    return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.STDOUT, timeout=timeout).strip()

# 1. Hitta tränar-PID (exkludera bash-wrapper och oss själva) och gå till processens verkliga cwd
pids = []
proc_args = ""
for line in sh("ps -eo pid,comm,args").splitlines():
    parts = line.strip().split(None, 2)
    if len(parts) == 3 and parts[1].startswith("python") and "train.py" in parts[2] and "read data/fas1" in parts[2]:
        pids.append(int(parts[0]))
        proc_args = parts[2]
if not pids:
    sys.exit("ERROR: Hittade ingen körande train.py read data/fas1")
pid = pids[-1]
os.chdir(os.readlink(f"/proc/{pid}/cwd"))

m_wdir = re.search(r"--weights(?:-dir)?\s+(\S+)", proc_args)
wdir_path = m_wdir.group(1) if m_wdir else "weights-fas1"
has_save = "--save" in proc_args

def read_manifest_meta():
    mf = os.path.join(wdir_path, "manifest.json")
    st = os.stat(mf)
    d = json.load(open(mf))
    return {
        "mtime": st.st_mtime,
        "age_s": round(time.time() - st.st_mtime, 1),
        "step": d.get("step"),
        "read_chars": d.get("read_chars"),
        "n_experts": d.get("n_experts"),
        "val": d.get("val"),
        "cfg": {k: v for k, v in (d.get("cfg") or {}).items() if not isinstance(v, (list, dict))},
        "lanes_shares": (d.get("lanes") or {}).get("shares"),
        "lanes_credit": (d.get("lanes") or {}).get("credit"),
    }

meta_before = read_manifest_meta()

# Kontrollera att vi inte är precis vid slutet av en ~34-minuters cykel (1850..2400s ålder med --save)
# Om age_s ligger i [1850, 2400] väntar vi tills checkpointen är klar + 45s så vi mäter ren läsning.
if has_save and 1850 < meta_before["age_s"] < 2400:
    t0 = time.time()
    while time.time() - t0 < 600:
        time.sleep(10)
        m_now = read_manifest_meta()
        if m_now["step"] != meta_before["step"] and m_now["age_s"] > 45:
            meta_before = m_now
            break

# 2. Hårdvaru- & systemfingeravtryck
has_nvidia = subprocess.call("which nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1", shell=True) == 0
if has_nvidia:
    gpu_info_str = sh("nvidia-smi --query-gpu=name,pci.device_id,driver_version,vbios_version,power.default_limit,power.max_limit,memory.total --format=csv,noheader")
else:
    gpu_info_str = sh("lspci -nn | grep -E 'VGA|Display' || true")

hw = {
    "hostname": sh("hostname"),
    "kernel": sh("uname -r"),
    "uptime": sh("uptime"),
    "cpu_model": sh("lscpu | grep 'Model name:' | sed 's/Model name:[[:space:]]*//'"),
    "cpu_cores_threads": sh("lscpu | grep -E '^CPU\\(s\\):|^Core\\(s\\) per socket:|^Thread\\(s\\) per core:'"),
    "cpu_mhz": sh("awk '/cpu MHz/{print $4}' /proc/cpuinfo"),
    "gpu_info": gpu_info_str,
    "gpu_unlock_targets": sh("cat /sys/module/gpu_unlock/parameters/targets 2>/dev/null || echo none"),
    "gpu_unlock_dmesg": sh("dmesg 2>/dev/null | grep -iE 'gpu_unlock|FWSEC' | tail -10 || true"),
    "ram_free_mb": sh("free -m"),
    "disks_lsblk": sh("lsblk -o NAME,ROTA,SIZE,TYPE,FSTYPE,MOUNTPOINT,MODEL"),
    "paths_resolved": {
        "weights_fas1": os.path.realpath("weights-fas1"),
        "data_fas1": os.path.realpath("data/fas1"),
        "cl_val": os.path.realpath("data/cl_val"),
    },
    "config_yaml": open("config.yaml").read(),
    "proc_ps": sh(f"ps -p {pid} -o pid,lstart,etimes,pcpu,pmem,rss,vsz,stat,cmd"),
}

def read_proc_io(p):
    out = {}
    for line in open(f"/proc/{p}/io"):
        k, v = line.split(":")
        out[k.strip()] = int(v.strip())
    return out

def read_proc_stat(p):
    raw = open(f"/proc/{p}/stat").read()
    after = raw[raw.rfind(")") + 2:].split()
    # fields after ')': state(0), ppid(1), pgrp(2), session(3), tty_nr(4), tpgid(5),
    # flags(6), minflt(7), cminflt(8), majflt(9), cmajflt(10), utime(11), stime(12)
    return {
        "state": after[0],
        "minflt": int(after[7]),
        "majflt": int(after[9]),
        "utime_ticks": int(after[11]),
        "stime_ticks": int(after[12]),
        "num_threads": int(after[17]),
        "rss_pages": int(after[21]),
    }

def read_proc_status(p):
    out = {}
    for line in open(f"/proc/{p}/status"):
        if line.startswith(("VmSize:", "VmRSS:", "VmPeak:", "VmSwap:", "Threads:", "voluntary_ctxt_switches:", "nonvoluntary_ctxt_switches:")):
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out

def read_diskstats():
    out = {}
    for line in open("/proc/diskstats"):
        p = line.split()
        if len(p) >= 14 and p[2] in ("sda", "sdb", "sdb1", "sdc", "sdc3", "nvme0n1", "nvme1n1", "nvme1n1p2"):
            out[p[2]] = {
                "reads_completed": int(p[3]),
                "sectors_read": int(p[5]),
                "read_ms": int(p[6]),
                "writes_completed": int(p[7]),
                "sectors_written": int(p[9]),
                "write_ms": int(p[10]),
                "io_in_progress": int(p[11]),
                "io_ms": int(p[12]),
                "weighted_io_ms": int(p[13]),
            }
    return out

def read_amd_gpu_sample():
    # Find discrete AMD GPU card (e.g. 0x7550 RX 9070)
    for cdir in sorted(glob.glob("/sys/class/drm/card[0-9]/device")):
        if not os.path.exists(f"{cdir}/mem_info_vram_total"):
            continue
        vtot = int(open(f"{cdir}/mem_info_vram_total").read().strip())
        if vtot < 4 * 1024**3:
            continue
        util_gpu = float(open(f"{cdir}/gpu_busy_percent").read().strip()) if os.path.exists(f"{cdir}/gpu_busy_percent") else 0.0
        util_mem = float(open(f"{cdir}/mem_busy_percent").read().strip()) if os.path.exists(f"{cdir}/mem_busy_percent") else 0.0
        vram_mib = round(int(open(f"{cdir}/mem_info_vram_used").read().strip()) / (1024**2), 1)
        hwmons = glob.glob(f"{cdir}/hwmon/hwmon*")
        power_w, clock_sm, clock_mem, temp_c = 0.0, 0.0, 0.0, 0.0
        if hwmons:
            hwm = hwmons[0]
            for pf in ("power1_average", "power1_input"):
                if os.path.exists(f"{hwm}/{pf}"):
                    power_w = round(int(open(f"{hwm}/{pf}").read().strip()) / 1e6, 2)
                    break
            if os.path.exists(f"{hwm}/freq1_input"):
                clock_sm = round(int(open(f"{hwm}/freq1_input").read().strip()) / 1e6, 1)
            if os.path.exists(f"{hwm}/freq2_input"):
                clock_mem = round(int(open(f"{hwm}/freq2_input").read().strip()) / 1e6, 1)
            if os.path.exists(f"{hwm}/temp1_input"):
                temp_c = round(int(open(f"{hwm}/temp1_input").read().strip()) / 1e3, 1)
        return [util_gpu, util_mem, vram_mib, power_w, clock_sm, clock_mem, temp_c]
    return [0.0]*7

# ==============================================================================
# FÖNSTER A: 60.0 s ostörd telemetri under ren läsning
# ==============================================================================
t_a0 = time.time()
io_a0 = read_proc_io(pid)
stat_a0 = read_proc_stat(pid)
status_a0 = read_proc_status(pid)
disk_a0 = read_diskstats()

gpu_samples = []
cpu_thermal_samples = []
for _ in range(12):
    if has_nvidia:
        g_raw = sh("nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,clocks.current.sm,clocks.current.memory,temperature.gpu --format=csv,noheader,nounits")
        vals = [float(x.strip()) for x in g_raw.split(",")]
    else:
        vals = read_amd_gpu_sample()
    ts_now = round(time.time() - t_a0, 2)
    gpu_samples.append({
        "ts": ts_now,
        "util_gpu": vals[0],
        "util_mem": vals[1],
        "vram_mib": vals[2],
        "power_w": vals[3],
        "clock_sm_mhz": vals[4],
        "clock_mem_mhz": vals[5],
        "temp_c": vals[6],
    })
    try:
        sj = json.loads(sh("sensors -j 2>/dev/null"))
        ct = sj.get("coretemp-isa-0000", {})
        nc = sj.get("nct6792-isa-0a20", {})
        gw = sj.get("gigabyte_wmi-virtual-0", {})
        pkg_c = ct.get("Package id 0", {}).get("temp1_input") or gw.get("temp2", {}).get("temp2_input")
        cpu_thermal_samples.append({
            "ts": ts_now,
            "pkg_c": pkg_c,
            "core0_c": ct.get("Core 0", {}).get("temp2_input") or gw.get("temp3", {}).get("temp3_input"),
            "core1_c": ct.get("Core 1", {}).get("temp3_input") or gw.get("temp4", {}).get("temp4_input"),
            "core2_c": ct.get("Core 2", {}).get("temp4_input") or gw.get("temp5", {}).get("temp5_input"),
            "core3_c": ct.get("Core 3", {}).get("temp5_input"),
            "systin_c": nc.get("SYSTIN", {}).get("temp1_input") or gw.get("temp1", {}).get("temp1_input"),
            "fan2_rpm": nc.get("fan2", {}).get("fan2_input"),
            "fan4_rpm": nc.get("fan4", {}).get("fan4_input"),
            "fan5_rpm": nc.get("fan5", {}).get("fan5_input"),
        })
    except Exception:
        pass
    time.sleep(5.0)

t_a1 = time.time()
dt_a = t_a1 - t_a0
io_a1 = read_proc_io(pid)
stat_a1 = read_proc_stat(pid)
status_a1 = read_proc_status(pid)
disk_a1 = read_diskstats()
sensors_after_a = sh("sensors 2>/dev/null || true")
meta_mid = read_manifest_meta()

# Beräkna deltan för Fönster A
hz = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
du_ticks = stat_a1["utime_ticks"] - stat_a0["utime_ticks"]
ds_ticks = stat_a1["stime_ticks"] - stat_a0["stime_ticks"]

disk_deltas = {}
for dev in disk_a0:
    d0, d1 = disk_a0[dev], disk_a1[dev]
    r_bytes = (d1["sectors_read"] - d0["sectors_read"]) * 512
    w_bytes = (d1["sectors_written"] - d0["sectors_written"]) * 512
    r_ios = d1["reads_completed"] - d0["reads_completed"]
    w_ios = d1["writes_completed"] - d0["writes_completed"]
    io_ms = d1["io_ms"] - d0["io_ms"]
    disk_deltas[dev] = {
        "read_mb_s": round(r_bytes / 1e6 / dt_a, 3),
        "write_mb_s": round(w_bytes / 1e6 / dt_a, 3),
        "read_iops": round(r_ios / dt_a, 2),
        "write_iops": round(w_ios / dt_a, 2),
        "util_pct": round((io_ms / 1000.0) / dt_a * 100.0, 2),
    }

window_a = {
    "duration_s": round(dt_a, 3),
    "checkpoint_interfered": meta_mid["step"] != meta_before["step"],
    "cpu_cores_user": round((du_ticks / hz) / dt_a, 4),
    "cpu_cores_sys": round((ds_ticks / hz) / dt_a, 4),
    "cpu_cores_total": round(((du_ticks + ds_ticks) / hz) / dt_a, 4),
    "minflt_per_s": round((stat_a1["minflt"] - stat_a0["minflt"]) / dt_a, 1),
    "majflt_per_s": round((stat_a1["majflt"] - stat_a0["majflt"]) / dt_a, 2),
    "proc_io_delta": {
        "rchar_mb_s": round((io_a1["rchar"] - io_a0["rchar"]) / 1e6 / dt_a, 3),
        "wchar_mb_s": round((io_a1["wchar"] - io_a0["wchar"]) / 1e6 / dt_a, 3),
        "read_bytes_mb_s": round((io_a1["read_bytes"] - io_a0["read_bytes"]) / 1e6 / dt_a, 3),
        "write_bytes_mb_s": round((io_a1["write_bytes"] - io_a0["write_bytes"]) / 1e6 / dt_a, 3),
        "syscr_per_s": round((io_a1["syscr"] - io_a0["syscr"]) / dt_a, 1),
        "syscw_per_s": round((io_a1["syscw"] - io_a0["syscw"]) / dt_a, 1),
    },
    "proc_io_cumulative": io_a1,
    "proc_status_start": status_a0,
    "proc_status_end": status_a1,
    "disk_deltas": disk_deltas,
    "gpu_samples": gpu_samples,
    "cpu_thermal_samples": cpu_thermal_samples,
    "sensors": sensors_after_a,
}

# ==============================================================================
# FÖNSTER B: 60.0 s py-spy record (20 Hz) + 20 st py-spy dump
# ==============================================================================
raw_file = f"/tmp/pyspy_baseline_{pid}.txt"
if os.path.exists(raw_file):
    os.remove(raw_file)

t_b0 = time.time()
pyspy_out = sh(f"/usr/local/bin/py-spy record --pid {pid} --rate 20 --duration 60 --format raw -o {raw_file}", timeout=90)
t_b1 = time.time()
raw_lines = open(raw_file).read().splitlines() if os.path.exists(raw_file) else []
if os.path.exists(raw_file):
    os.remove(raw_file)

# 20 st snabba py-spy dump (0.25s emellan = ~5s) för att verifiera MainThread vs Thread 4758 vs expert-writer
dumps = []
for _ in range(20):
    try:
        d_txt = sh(f"/usr/local/bin/py-spy dump --nonblocking --pid {pid}", timeout=10)
        dumps.append(d_txt)
    except Exception:
        pass
    time.sleep(0.25)

meta_after = read_manifest_meta()

# Klassificera raw_lines
buckets = {
    "backward_cpp_autograd": 0,
    "backward_recompute_moe": 0,
    "forward_moe_gemm": 0,
    "forward_moe_route": 0,
    "forward_trunk_recur": 0,
    "paging_ram_vram": 0,
    "paging_disk_read": 0,
    "optimizer_and_clip": 0,
    "bg_expert_writer_disk": 0,
    "other": 0,
}
top_stacks = []

for line in raw_lines:
    if not line.strip():
        continue
    idx = line.rfind(" ")
    if idx == -1:
        continue
    stack = line[:idx].strip()
    cnt = int(line[idx+1:].strip())
    top_stacks.append((cnt, stack if stack else "<C++_autograd_thread_no_python_frame>"))

    if not stack:
        buckets["backward_cpp_autograd"] += cnt
    elif "_write_loop" in stack or "_to_disk" in stack:
        buckets["bg_expert_writer_disk"] += cnt
    elif "recompute_fn" in stack or "unpack_hook" in stack:
        buckets["backward_recompute_moe"] += cnt
    elif "train.py:1332" in stack or "train.py:1354" in stack or "_engine_run_backward" in stack:
        buckets["backward_cpp_autograd"] += cnt
    elif any(k in stack for k in ("train.py:1333", "train.py:1338", "train.py:1339", "train.py:1355", "train.py:1360", "train.py:1361", "train.py:1372", "clip_grad", "optimizer.py", "minagi/muon.py", "_own_moments", "_rate_after", "_steer_bias")):
        buckets["optimizer_and_clip"] += cnt
    elif "_from_disk" in stack or "read_npz" in stack or "fetch (" in stack:
        buckets["paging_disk_read"] += cnt
    elif "minagi/paged.py" in stack and ("_rearrange" in stack or "_entry" in stack or "_place" in stack or "admit" in stack):
        buckets["paging_ram_vram"] += cnt
    elif "run_exact" in stack:
        buckets["forward_moe_gemm"] += cnt
    elif "minagi/pool.py" in stack:
        buckets["forward_moe_route"] += cnt
    elif "minagi/recur.py" in stack or "minagi/model.py" in stack or "minagi/stream.py" in stack:
        buckets["forward_trunk_recur"] += cnt
    else:
        buckets["other"] += cnt

top_stacks.sort(reverse=True)
total_samples = sum(buckets.values())

# Analysera de 20 py-spy dumpsen
dump_summary = {
    "total_dumps": len(dumps),
    "main_in_backward_1332": 0,
    "main_in_forward_1324": 0,
    "main_in_clip_or_opt_1333_1339": 0,
    "cpp_autograd_thread_active": 0,
    "expert_writer_active": 0,
}
for d_txt in dumps:
    if "cmd_read (train.py:1332)" in d_txt or "cmd_read (train.py:1354)" in d_txt or "_engine_run_backward" in d_txt:
        dump_summary["main_in_backward_1332"] += 1
    elif "cmd_read (train.py:1324)" in d_txt or "cmd_read (train.py:1346)" in d_txt:
        dump_summary["main_in_forward_1324"] += 1
    elif any(k in d_txt for k in ("cmd_read (train.py:1333)", "cmd_read (train.py:1339)", "cmd_read (train.py:1355)", "cmd_read (train.py:1361)", "cmd_read (train.py:1372)")):
        dump_summary["main_in_clip_or_opt_1333_1339"] += 1
    if re.search(r'Thread \d+ \(active\)\s*$', d_txt, re.M):
        dump_summary["cpp_autograd_thread_active"] += 1
    if re.search(r'Thread \d+ \(active\): "expert-writer"', d_txt):
        dump_summary["expert_writer_active"] += 1

window_b = {
    "duration_s": round(t_b1 - t_b0, 3),
    "checkpoint_interfered": meta_after["step"] != meta_mid["step"],
    "pyspy_Banner": pyspy_out,
    "total_samples": total_samples,
    "buckets_count": buckets,
    "buckets_pct": {k: round(v * 100.0 / total_samples, 2) if total_samples else 0.0 for k, v in buckets.items()},
    "top_15_stacks": [{"count": c, "pct": round(c * 100.0 / total_samples, 2), "stack": s} for c, s in top_stacks[:15]],
    "dump_verification_20": dump_summary,
}

# ==============================================================================
# LAGER 1: Logg- och checkpoint-historik (Föregående vs Nuvarande session)
# ==============================================================================
log_text = open(os.path.expanduser("~/train-fas1-gpu.log"), errors="replace").read()
parts = re.split(r"^===== .* =====$", log_text, flags=re.M)
pre_log = parts[-2] if len(parts) > 1 else ""
cur_log = parts[-1] if len(parts) > 1 else log_text

sample_pat = re.compile(
    r"samples -> runs/samples\.txt\s+train ([\d.]+)\s+held-out ([\d.]+)(?:\s+logit ([\d.]+))?\s+signal ([\d.]+)\s+\|\s+"
    r"([\d.]+) experts loaded onto the card per chunk, RAM hit rate ([\d.]+)\s+\|\s+"
    r"context [\d,]+\s+reading ([\d,]+) char/s, writing ([\d.]+) char/s\s+\((\d+) min\)"
)

def parse_samples_from_log(txt):
    rows = []
    for m in sample_pat.finditer(txt):
        rows.append({
            "train": float(m.group(1)),
            "heldout": float(m.group(2)),
            "logit": float(m.group(3)) if m.group(3) else None,
            "signal": float(m.group(4)),
            "experts_per_chunk": float(m.group(5)),
            "ram_hit": float(m.group(6)),
            "reading_char_s": float(m.group(7).replace(",", "")),
            "writing_char_s": float(m.group(8)),
            "elapsed_min": int(m.group(9)),
        })
    return rows

pre_rows = parse_samples_from_log(pre_log)
cur_rows = parse_samples_from_log(cur_log)

# Läs även step + kumulativa tecken ur runs/samples.txt för exakt väggklocka
samples_hdr_pat = re.compile(
    r"step ([\d,]+)\s+([\d.]+)M of ([\d,]+)M characters \(([\d.]+)%\)\s+(\d+) min\s+(\d+) experts"
)
samples_headers = []
for m in samples_hdr_pat.finditer(open("runs/samples.txt", errors="replace").read()):
    samples_headers.append({
        "step": int(m.group(1).replace(",", "")),
        "read_m": float(m.group(2)),
        "total_m": float(m.group(3).replace(",", "")),
        "pct": float(m.group(4)),
        "elapsed_min": int(m.group(5)),
        "n_experts": int(m.group(6)),
    })

print(json.dumps({
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "pid": pid,
    "meta_before": meta_before,
    "meta_after": meta_after,
    "hardware": hw,
    "window_a_60s_telemetry": window_a,
    "window_b_60s_pyspy": window_b,
    "pre_run_last20_rows": pre_rows[-20:],
    "cur_run_all_rows": cur_rows,
    "samples_headers_last60": samples_headers[-60:],
}))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=HOST, help="Target SSH host (<WOODY_HOST> for Woody, <LAB_HOST> for lab)")
    ap.add_argument("--user", default=None, help="SSH user (auto: tomtom for .199, mimir for .125)")
    ap.add_argument("--out", default="/vault/01-Projekt/personliga/baslinje-data-2026-10-27.json")
    args = ap.parse_args()
    ssh_user = args.user or ("tomtom" if args.host.endswith(".199") else USER)

    pw = get_password()
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(args.host, username=ssh_user, password=pw, timeout=20)

    sftp = c.open_sftp()
    remote_script = "/tmp/run_labb_baslinje_probe.py"
    with sftp.file(remote_script, "w") as f:
        f.write(REMOTE_PROBE)
    sftp.close()

    print("Kör Fönster A (60s telemetri) + Fönster B (60s py-spy + 20 dumps) på labben (~130s)...", flush=True)
    _, so, se = c.exec_command(f"python3 {remote_script}; rm -f {remote_script}", timeout=300)
    out = so.read().decode(errors="replace")
    err = se.read().decode(errors="replace")
    c.close()

    if err.strip():
        print("STDERR:", err, file=sys.stderr)

    data = json.loads(out)

    # Beräkna aggregerad statistik i Python
    pre20 = data["pre_run_last20_rows"]
    raw_cur_all = data["cur_run_all_rows"]
    # Isolera aktuell process genom sista monotona ökningen av elapsed_min
    # (manuella nohup-omstarter saknar ibland =====-separator i loggen)
    cur_all = []
    for r in reversed(raw_cur_all):
        if not cur_all or r["elapsed_min"] < cur_all[-1]["elapsed_min"]:
            cur_all.append(r)
        else:
            break
    cur_all.reverse()
    cur_steady = cur_all[1:] if len(cur_all) > 1 else cur_all  # Exkludera checkpoint #1 (kallstart)

    # Matcha steady-state i samples_headers (där elapsed_min ökar monotont i aktuell körning)
    hdrs = data["samples_headers_last60"]
    cur_hdrs = []
    for h in reversed(hdrs):
        if not cur_hdrs or h["elapsed_min"] < cur_hdrs[-1]["elapsed_min"]:
            cur_hdrs.append(h)
        else:
            break
    cur_hdrs.reverse()
    cur_hdrs_steady = cur_hdrs[1:] if len(cur_hdrs) > 1 else cur_hdrs

    wall_steady = {}
    if len(cur_hdrs_steady) >= 2:
        h0, h1 = cur_hdrs_steady[0], cur_hdrs_steady[-1]
        dt_s = (h1["elapsed_min"] - h0["elapsed_min"]) * 60.0
        d_steps = h1["step"] - h0["step"]
        d_chars = d_steps * 2048  # Exakt chunk = 2048 tecken/steg
        wall_steady = {
            "start_step": h0["step"],
            "end_step": h1["step"],
            "delta_steps": d_steps,
            "delta_chars_exact": d_chars,
            "delta_time_min": h1["elapsed_min"] - h0["elapsed_min"],
            "delta_time_h": round(dt_s / 3600.0, 2),
            "wall_clock_char_s": round(d_chars / dt_s, 2) if dt_s > 0 else 0,
            "wall_clock_step_s": round(d_steps / dt_s, 4) if dt_s > 0 else 0,
        }

    # Kumulativ I/O över hela processens livstid (från etimes)
    ps_line = data["hardware"]["proc_ps"].splitlines()[-1].split()
    # ps -o pid,lstart(5 cols),etimes,pcpu,pmem,rss,vsz,stat,cmd
    etimes = int(ps_line[6])
    cum_io = data["window_a_60s_telemetry"]["proc_io_cumulative"]
    # Härled processens startsteg dynamiskt ur föregående sessions sista checkpoint i samples_headers
    prev_idx = len(hdrs) - len(cur_hdrs) - 1
    if prev_idx >= 0:
        start_step_proc = hdrs[prev_idx]["step"]
    elif len(cur_hdrs) >= 2:
        step_per_min = (cur_hdrs[-1]["step"] - cur_hdrs[0]["step"]) / max(1, cur_hdrs[-1]["elapsed_min"] - cur_hdrs[0]["elapsed_min"])
        start_step_proc = int(round(cur_hdrs[0]["step"] - cur_hdrs[0]["elapsed_min"] * step_per_min))
    else:
        start_step_proc = data["meta_after"]["step"] - max(1, int(etimes * 0.9))
    cur_step_proc = data["meta_after"]["step"]
    proc_read_chars = max(2048, (cur_step_proc - start_step_proc) * 2048)

    lifetime_io = {
        "process_etimes_s": etimes,
        "process_etimes_h": round(etimes / 3600.0, 2),
        "process_steps": cur_step_proc - start_step_proc,
        "process_read_chars": proc_read_chars,
        "process_wall_char_s_including_coldstart": round(proc_read_chars / etimes, 2),
        "cum_read_bytes_gb": round(cum_io["read_bytes"] / 1e9, 2),
        "cum_write_bytes_gb": round(cum_io["write_bytes"] / 1e9, 2),
        "avg_disk_read_mb_s": round(cum_io["read_bytes"] / 1e6 / etimes, 2),
        "avg_disk_write_mb_s": round(cum_io["write_bytes"] / 1e6 / etimes, 2),
        "avg_disk_write_tb_per_day": round(cum_io["write_bytes"] / 1e12 * 86400 / etimes, 3),
        "kb_disk_io_per_read_char": round((cum_io["read_bytes"] + cum_io["write_bytes"]) / 1e3 / proc_read_chars, 2),
    }

    gpu_s = data["window_a_60s_telemetry"]["gpu_samples"]
    gpu_summary = {
        "util_gpu_pct": stats_summary([x["util_gpu"] for x in gpu_s]),
        "util_mem_pct": stats_summary([x["util_mem"] for x in gpu_s]),
        "power_w": stats_summary([x["power_w"] for x in gpu_s]),
        "clock_sm_mhz": stats_summary([x["clock_sm_mhz"] for x in gpu_s]),
        "temp_c": stats_summary([x["temp_c"] for x in gpu_s]),
        "vram_mib": stats_summary([x["vram_mib"] for x in gpu_s]),
        "pct_samples_ge_90_util": round(sum(1 for x in gpu_s if x["util_gpu"] >= 90) * 100.0 / len(gpu_s), 1),
    }

    ct_s = data["window_a_60s_telemetry"].get("cpu_thermal_samples", [])
    cpu_thermal_summary = {}
    if ct_s:
        for k in ("pkg_c", "core0_c", "core1_c", "core2_c", "core3_c", "systin_c", "fan2_rpm", "fan4_rpm", "fan5_rpm"):
            vals_k = [x[k] for x in ct_s if x.get(k) is not None]
            if vals_k:
                cpu_thermal_summary[k] = stats_summary(vals_k)

    data["aggregated_baseline"] = {
        "pre_optimization_20_checkpoints": {
            "reading_char_s": stats_summary([x["reading_char_s"] for x in pre20]),
            "writing_char_s": stats_summary([x["writing_char_s"] for x in pre20]),
            "ram_hit_rate": stats_summary([x["ram_hit"] for x in pre20]),
            "experts_per_chunk": stats_summary([x["experts_per_chunk"] for x in pre20]),
        },
        "current_coldstart_checkpoint_1": cur_all[0] if cur_all else None,
        "current_steady_state_checkpoints": {
            "count": len(cur_steady),
            "reading_char_s": stats_summary([x["reading_char_s"] for x in cur_steady]),
            "writing_char_s": stats_summary([x["writing_char_s"] for x in cur_steady]),
            "ram_hit_rate": stats_summary([x["ram_hit"] for x in cur_steady]),
            "experts_per_chunk": stats_summary([x["experts_per_chunk"] for x in cur_steady]),
            "train_loss": stats_summary([x["train"] for x in cur_steady]),
            "heldout_loss": stats_summary([x["heldout"] for x in cur_steady]),
            "wall_clock_steady": wall_steady,
        },
        "lifetime_process_io": lifetime_io,
        "window_a_gpu_summary": gpu_summary,
        "window_a_cpu_thermal_summary": cpu_thermal_summary,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"Sparade komplett baslinje-JSON till: {args.out}")
    print(json.dumps(data["aggregated_baseline"], indent=2, ensure_ascii=False))
    print("\n=== WINDOW A (60s OSTÖRD TELEMETRI) ===")
    wa = dict(data["window_a_60s_telemetry"])
    wa.pop("gpu_samples", None)
    wa.pop("cpu_thermal_samples", None)
    wa.pop("sensors", None)
    print(json.dumps(wa, indent=2, ensure_ascii=False))
    print("\n=== WINDOW B (60s PY-SPY @ 20 Hz + 20 DUMPS) ===")
    print(json.dumps(data["window_b_60s_pyspy"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
