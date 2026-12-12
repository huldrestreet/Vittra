#!/usr/bin/env python3
"""Vittra Skolprov v1 — Read-only behavioral exam runner for Mellantest v2 (R3 -> R8).

Usage:
  # Verify exam tasks & grading sandbox locally (no GPU/weights needed):
  python3 benchmarks/skolprov/run_skolprov_v1.py --self-test

  # Run full 62-task exam read-only against a sealed Vittra checkpoint:
  python3 benchmarks/skolprov/run_skolprov_v1.py \
      --weights-dir /path/to/archive-runda4-final \
      --round R4 \
      --out-dir benchmarks/mellantest \
      --device cuda --resident 64
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from collections import Counter

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXAM = Path(__file__).resolve().parent / "skolprov_v1.json"

HAYSTACK_SV = (
    "Under hösten samlades observationer från flera väderstationer längs västkusten. "
    "Vindriktningen skiftade långsamt mellan sydväst och nordost medan molntäcket drog in över dalen. "
    "I loggboken antecknades temperatur, lufttryck och nederbörd var sjätte timme utan avbrott. "
)
HAYSTACK_EN = (
    "Throughout autumn, field observers recorded routine measurements across the coastal stations. "
    "Barometric pressure drifted slowly while mist moved along the ridge and across the harbor. "
    "Every six hours the logbook received standard notes on wind speed, cloud cover, and visibility. "
)


def build_context_prompt(task: dict) -> str:
    filler = HAYSTACK_SV if task["lang"] == "sv" else HAYSTACK_EN
    needle = task["needle"]
    question = task["question"]
    target = int(task["target_chars"])
    budget = max(200, target - len(needle) - len(question) - 4)
    reps = (budget // len(filler)) + 2
    full = (filler * reps)[:budget]
    pos = task["needle_pos"]
    if pos == "start":
        body = f"{needle}\n\n{full}"
    elif pos == "middle":
        mid = len(full) // 2
        cut = full.find(". ", mid)
        cut = cut + 2 if cut != -1 else mid
        body = f"{full[:cut]}\n{needle}\n{full[cut:]}"
    else:
        body = f"{full}\n\n{needle}"
    return body + question


def extract_python_body(prompt: str, generated: str) -> str:
    """Keep indented function body lines until dedent or stop marker."""
    lines = generated.splitlines()
    kept = []
    for line in lines:
        if line.strip().startswith(("```", "<|endoftext|>", "</bot>", "# Test")):
            break
        if line.strip() == "":
            kept.append("")
            continue
        if line[0] in (" ", "\t"):
            kept.append(line)
        else:
            break
    return prompt + "\n".join(kept) + "\n"


def run_python_sandbox(code: str, tests: list[str], timeout_s: float = 2.0) -> tuple[bool, str]:
    """Execute generated function + assertions in an isolated subprocess."""
    script = code + "\n" + "\n".join(tests) + "\nprint('__PASS__')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tmp_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        ok = proc.returncode == 0 and "__PASS__" in proc.stdout
        err = (proc.stderr or proc.stdout).strip()[:300]
        return ok, ("OK" if ok else err)
    except subprocess.TimeoutExpired:
        return False, f"TIMEOUT ({timeout_s}s)"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def grade_math(generated: str, expected: float) -> dict:
    has_think = "<think>" in generated
    closed_think = "</think>" in generated
    tail = generated.split("</think>")[-1] if closed_think else generated
    first_line = tail.strip().splitlines()[0] if tail.strip() else ""
    nums = re.findall(r"-?\d+(?:[.,]\d+)?", first_line)
    parsed = None
    exact = False
    if nums:
        try:
            parsed = float(nums[-1].replace(",", "."))
            exact = abs(parsed - float(expected)) < 1e-6
        except ValueError:
            pass
    return {
        "pass": exact,
        "parsed": parsed,
        "expected": expected,
        "has_think": has_think,
        "closed_think": closed_think,
    }


def chrf_score(hyp: str, ref: str, n: int = 6) -> float:
    """Lightweight character n-gram F-score (chrF, beta=2)."""
    hyp, ref = hyp.strip(), ref.strip()
    if not hyp or not ref:
        return 0.0
    ps, rs = [], []
    for k in range(1, n + 1):
        h_ng = Counter(hyp[i:i + k] for i in range(max(0, len(hyp) - k + 1)))
        r_ng = Counter(ref[i:i + k] for i in range(max(0, len(ref) - k + 1)))
        if not h_ng or not r_ng:
            continue
        overlap = sum((h_ng & r_ng).values())
        ps.append(overlap / sum(h_ng.values()))
        rs.append(overlap / sum(r_ng.values()))
    if not ps:
        return 0.0
    p = sum(ps) / len(ps)
    r = sum(rs) / len(rs)
    if p + r == 0:
        return 0.0
    beta2 = 4.0
    return (1 + beta2) * p * r / (beta2 * p + r)


def grade_translation(generated: str, task: dict) -> dict:
    line = generated.strip().splitlines()[0] if generated.strip() else ""
    low = line.lower()
    nums = task.get("must_contain_numbers", [])
    if nums:
        if task["id"] == "tr_en_sv_02":
            nums_ok = any(n in line for n in nums)
        else:
            nums_ok = all(n in line for n in nums)
    else:
        nums_ok = True
    any_list = task.get("must_contain_any", [])
    any_ok = (not any_list) or any(w.lower() in low for w in any_list)
    ents = task.get("must_contain_entities", [])
    ent_ok = all(e.lower() in low for e in ents)
    score = round(chrf_score(line, task["reference"]), 4)
    return {
        "pass": bool(nums_ok and any_ok and ent_ok),
        "chrf": score,
        "nums_ok": nums_ok,
        "any_ok": any_ok,
        "ent_ok": ent_ok,
    }


def grade_context_recall(generated: str, task: dict) -> dict:
    first = generated.strip().splitlines()[0].lower() if generated.strip() else ""
    kws = [k.lower() for k in task["expected_keywords"]]
    hit = all(k in first for k in kws)
    return {"pass": hit, "matched": [k for k in kws if k in first], "expected": kws}


def rep_8gram(text: str) -> float:
    if len(text) < 16:
        return 0.0
    grams = [text[i:i + 8] for i in range(len(text) - 7)]
    return round(1.0 - len(set(grams)) / max(1, len(grams)), 4)


def run_self_test(exam: dict) -> int:
    print(f"Running Skolprov v{exam['version']} self-test ({len(exam['tasks'])} tasks)...")
    py_ok = py_tot = 0
    tr_ok = tr_tot = 0
    ctx_ok = ctx_tot = 0
    for t in exam["tasks"]:
        cat = t["category"]
        if cat == "python":
            py_tot += 1
            code = t["prompt"] + t["ref_body"]
            ok, msg = run_python_sandbox(code, t["tests"])
            if not ok:
                print(f"  FAIL {t['id']}: {msg}")
            else:
                py_ok += 1
        elif cat == "translation":
            tr_tot += 1
            g = grade_translation(t["reference"], t)
            if not g["pass"]:
                print(f"  FAIL {t['id']}: {g}")
            else:
                tr_ok += 1
        elif cat == "context_recall":
            ctx_tot += 1
            p = build_context_prompt(t)
            assert t["needle"] in p, f"Needle missing in {t['id']}"
            assert abs(len(p) - t["target_chars"]) < 120, f"Length mismatch in {t['id']}: {len(p)}"
            g = grade_context_recall(" ".join(t["expected_keywords"]), t)
            assert g["pass"], f"Context grader failed on {t['id']}"
            ctx_ok += 1
    print(f"Self-test complete: python={py_ok}/{py_tot}, translation={tr_ok}/{tr_tot}, context={ctx_ok}/{ctx_tot}")
    return 0 if (py_ok == py_tot and tr_ok == tr_tot and ctx_ok == ctx_tot) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Vittra Skolprov v1 runner (Mellantest v2)")
    ap.add_argument("--exam", type=Path, default=DEFAULT_EXAM)
    ap.add_argument("--self-test", action="store_true", help="Verify all tasks and sandbox graders without GPU")
    ap.add_argument("--weights-dir", type=Path, default=None)
    ap.add_argument("--round", default="R4")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "benchmarks" / "mellantest")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resident", type=int, default=64,
                    help="Expected resident VRAM slots; verified against loaded pool (fails on mismatch unless --allow-resident-mismatch)")
    ap.add_argument("--allow-resident-mismatch", action="store_true",
                    help="Log actual resident slots without aborting if checkpoint resident != --resident")
    ap.add_argument("--max-new", type=int, default=220)
    args = ap.parse_args()

    exam = json.loads(args.exam.read_text(encoding="utf-8"))
    if args.self_test:
        return run_self_test(exam)

    if not args.weights_dir:
        print("Pass --self-test or --weights-dir <checkpoint_dir>", file=sys.stderr)
        return 2

    # Live read-only generation via serve.load(..., learn=False) + serve.stream()
    sys.path.insert(0, str(REPO_ROOT))
    import serve  # type: ignore

    model = serve.load(str(args.weights_dir), device=args.device, learn=False)
    pool = getattr(model, "pool", None)
    actual_resident = int(pool.n_resident()) if (pool is not None and hasattr(pool, "n_resident")) else (
        int(getattr(pool, "resident", 0)) if pool is not None else None
    )
    if actual_resident is not None and args.resident and actual_resident != args.resident:
        msg = (
            f"Resident slot mismatch: requested --resident={args.resident}, "
            f"but loaded checkpoint pool has resident={actual_resident}. "
            f"Prepare a {args.resident}-slot eval view or pass --allow-resident-mismatch."
        )
        if not args.allow_resident_mismatch:
            print(f"ERROR: {msg}", file=sys.stderr)
            return 2
        print(f"WARN: {msg}", file=sys.stderr)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.out_dir / f"skolprov-{args.round}-raw.jsonl"
    sum_path = args.out_dir / f"skolprov-{args.round}-summary.json"

    stats = {k: {"pass": 0, "total": 0} for k in exam["categories"]}
    chrf_vals, rep_vals = [], []
    t0 = time.time()

    with raw_path.open("w", encoding="utf-8") as fout:
        for task in exam["tasks"]:
            cat = task["category"]
            prompt = build_context_prompt(task) if cat == "context_recall" else task["prompt"]
            chunks = []
            for ev in serve.stream(prompt, max_new=args.max_new):
                if isinstance(ev, str):
                    chunks.append(ev)
                elif isinstance(ev, dict):
                    tok_s = ev.get("t") if "t" in ev else ev.get("text", "")
                    if tok_s:
                        chunks.append(tok_s)
                so_far = "".join(chunks)
                if cat in ("math", "translation", "context_recall") and "\n" in so_far.lstrip():
                    break
                if cat == "voice_uncertainty" and "</bot>" in so_far:
                    break
            generated = "".join(chunks).split("</bot>")[0]

            stats[cat]["total"] += 1
            if cat == "python":
                code = extract_python_body(prompt, generated)
                ok, msg = run_python_sandbox(code, task["tests"])
                grade = {"pass": ok, "detail": msg}
            elif cat == "math":
                grade = grade_math(generated, task["expected"])
            elif cat == "translation":
                grade = grade_translation(generated, task)
                chrf_vals.append(grade["chrf"])
            elif cat == "context_recall":
                grade = grade_context_recall(generated, task)
            else:
                r8 = rep_8gram(generated)
                rep_vals.append(r8)
                grade = {
                    "pass": r8 < 0.25 and len(generated.strip()) >= 20,
                    "metric": "prose_fluency_r8",
                    "rep_8gram": r8,
                    "chars": len(generated),
                }

            if grade.get("pass"):
                stats[cat]["pass"] += 1
            fout.write(json.dumps({
                "id": task["id"], "category": cat, "lang": task["lang"],
                "prompt_chars": len(prompt), "generated": generated, "grade": grade,
            }, ensure_ascii=False) + "\n")

    summary = {
        "exam_version": exam["version"],
        "round": args.round,
        "weights_dir": str(args.weights_dir),
        "resident": actual_resident if actual_resident is not None else args.resident,
        "resident_requested": args.resident,
        "resident_actual": actual_resident,
        "elapsed_s": round(time.time() - t0, 1),
        "scores": stats,
        "mean_translation_chrf": round(sum(chrf_vals) / max(1, len(chrf_vals)), 4),
        "mean_prose_rep8": round(sum(rep_vals) / max(1, len(rep_vals)), 4),
        "raw_jsonl": str(raw_path.name),
        "grading_notes": {
            "voice_uncertainty": "Automatic gate measures prose_fluency_r8 (rep_8gram < 0.25 and chars >= 20), not calibrated epistemic uncertainty."
        },
    }
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
