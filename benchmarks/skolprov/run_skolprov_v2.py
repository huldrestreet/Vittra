#!/usr/bin/env python3
"""Vittra Skolprov v2 — High-Resolution Behavioral Probe (2026-12-17):
  Part A: 200 procedurally generated 3-shot arithmetic tasks (50 +, 50 -, 50 *, 50 /; 100 sv + 100 en)
  Part B: 48 4-way logprob forced-choice tasks (16 sv facts/NO/SO, 16 en science/civics, 16 Python)
          Chance baseline = 25.0%. Reports accuracy + mean logprob margin (correct - best distractor).
"""
from __future__ import annotations

import json, math, os, random, re, sys, time
from pathlib import Path
import torch

ROOT = Path(os.environ.get("VITTRA_R5_BENCH_DIR", "."))
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
from minagi.recur import load_recur
from minagi.tokenizer import ByteTokenizer, IncrementalByteDecoder
from minagi.precision import set_compute_dtype, amp

set_compute_dtype("bf16")
dev = torch.device("cuda")
tok = ByteTokenizer()

# --- Build deterministic 200 arithmetic tasks (seed=42) ---
def build_math_200():
    rng = random.Random(42)
    tasks = []
    # 50 addition, 50 subtraction, 50 multiplication, 50 exact integer division (half sv, half en)
    for i in range(50):
        lang = "sv" if i < 25 else "en"
        a, b = rng.randint(2, 49), rng.randint(2, 49)
        tasks.append(("add", lang, f"{a} + {b}", str(a + b)))
    for i in range(50):
        lang = "sv" if i < 25 else "en"
        a = rng.randint(15, 99)
        b = rng.randint(2, a - 1)
        tasks.append(("sub", lang, f"{a} - {b}", str(a - b)))
    for i in range(50):
        lang = "sv" if i < 25 else "en"
        a, b = rng.randint(2, 12), rng.randint(2, 12)
        tasks.append(("mul", lang, f"{a} * {b}", str(a * b)))
    for i in range(50):
        lang = "sv" if i < 25 else "en"
        b = rng.randint(2, 12)
        q = rng.randint(2, 12)
        a = b * q
        tasks.append(("div", lang, f"{a} / {b}", str(q)))
    return tasks

SHOTS_SV = (
    "Beräkna 10 + 5.\nSvar: 15\n\n"
    "Beräkna 20 - 7.\nSvar: 13\n\n"
    "Beräkna 4 * 6.\nSvar: 24\n\n"
)
SHOTS_EN = (
    "Calculate 10 + 5.\nAnswer: 15\n\n"
    "Calculate 20 - 7.\nAnswer: 13\n\n"
    "Calculate 4 * 6.\nAnswer: 24\n\n"
)

# --- 48 4-way forced-choice logprob tasks (first option is always correct; scored independently) ---
MC_TASKS = [
    # 16 Swedish facts / NO / SO
    ("sv_fact", "Sveriges huvudstad heter ", ["Stockholm", "Wien", "Oslo", "Köpenhamn"]),
    ("sv_fact", "Sveriges riksdag har ", ["349 ledamöter", "100 ledamöter", "12 ledamöter", "999 ledamöter"]),
    ("sv_fact", "Vid fotosyntesen använder gröna växter solljus för att omvandla koldioxid och vatten till ", ["socker och syre", "järn och kväve", "salt och sand", "plast och olja"]),
    ("sv_fact", "Vatten fryser till is vid normalt lufttryck vid ", ["0 grader Celsius", "50 grader Celsius", "100 grader Celsius", "-50 grader Celsius"]),
    ("sv_fact", "Den planet som ligger närmast solen heter ", ["Merkurius", "Jupiter", "Saturnus", "Neptunus"]),
    ("sv_fact", "Jordens närmaste stjärna är ", ["solen", "månen", "Mars", "Venus"]),
    ("sv_fact", "Grundämnet med kemisk beteckning O är ", ["syre", "guld", "järn", "kol"]),
    ("sv_fact", "Grundämnet med kemisk beteckning H är ", ["väte", "helium", "koppar", "silver"]),
    ("sv_fact", "Is flyter på flytande vatten eftersom is har ", ["lägre densitet än vatten", "högre temperatur än vatten", "högre densitet än vatten", "tyngre atomer än vatten"]),
    ("sv_fact", "Sveriges största sjö till ytan är ", ["Vänern", "Mälaren", "Hjälmaren", "Siljan"]),
    ("sv_fact", "Ett år på jorden motsvarar tiden det tar för jorden att ", ["gå ett varv runt solen", "rotera ett varv runt sin axel", "gå ett varv runt månen", "korsa Vintergatan"]),
    ("sv_fact", "I en demokrati utgår all offentlig makt från ", ["folket", "kungen ensam", "militären", "domstolarna ensamma"]),
    ("sv_fact", "Sveriges nuvarande grundlagar är till antalet ", ["fyra", "en", "tolv", "tjugo"]),
    ("sv_fact", "Människans hjärta har till huvuduppgift att ", ["pumpa blod genom kroppen", "smälta maten i magen", "producera insulin", "filtrera ljud i örat"]),
    ("sv_fact", "Sveriges näst största stad är ", ["Göteborg", "Kiruna", "Visby", "Luleå"]),
    ("sv_fact", "Ljud färdas snabbast i ", ["fasta material", "vakuum", "tomma rymden", "kall luft"]),
    # 16 English facts / science / civics
    ("en_fact", "The capital of France is ", ["Paris", "Berlin", "Madrid", "Vienna"]),
    ("en_fact", "The chemical symbol for water is ", ["H2O", "CO2", "NaCl", "O2"]),
    ("en_fact", "Photosynthesis converts sunlight, water, and carbon dioxide into ", ["glucose and oxygen", "iron and nitrogen", "oil and coal", "salt and helium"]),
    ("en_fact", "In a constitutional democracy, the separation of powers divides government into ", ["executive, legislative, and judicial branches", "military, police, and banks", "kings, dukes, and knights", "schools, hospitals, and farms"]),
    ("en_fact", "Water boils at standard atmospheric pressure at ", ["100 degrees Celsius", "0 degrees Celsius", "25 degrees Celsius", "500 degrees Celsius"]),
    ("en_fact", "The largest planet in our solar system is ", ["Jupiter", "Mercury", "Mars", "Venus"]),
    ("en_fact", "DNA stands for ", ["deoxyribonucleic acid", "digital network address", "dynamic nitrogen alloy", "direct nuclear atom"]),
    ("en_fact", "The force that keeps planets in orbit around the Sun is ", ["gravity", "magnetism", "friction", "evaporation"]),
    ("en_fact", "Ice floats on liquid water because ice is ", ["less dense than liquid water", "hotter than liquid water", "heavier than iron", "more dense than liquid water"]),
    ("en_fact", "The speed of light is faster than ", ["the speed of sound", "zero", "itself", "nothing"]),
    ("en_fact", "The powerhouse organelle of a eukaryotic cell is the ", ["mitochondrion", "ribosome", "cell wall", "vacuole"]),
    ("en_fact", "The continent with the largest land area is ", ["Asia", "Europe", "Australia", "Antarctica"]),
    ("en_fact", "An atom's nucleus contains protons and ", ["neutrons", "photons", "planets", "molecules"]),
    ("en_fact", "The capital of Japan is ", ["Tokyo", "Seoul", "Beijing", "Bangkok"]),
    ("en_fact", "A triangle's interior angles always sum to ", ["180 degrees", "90 degrees", "360 degrees", "45 degrees"]),
    ("en_fact", "The Roman Empire had its original capital in ", ["Rome", "London", "Stockholm", "Moscow"]),
    # 16 Python / code comprehension
    ("python", "In Python, `len([10, 20, 30])` evaluates to ", ["3", "2", "30", "60"]),
    ("python", "In Python, `2 ** 3` evaluates to ", ["8", "6", "9", "5"]),
    ("python", "In Python, `10 // 3` evaluates to ", ["3", "3.33", "1", "30"]),
    ("python", "In Python, `10 % 3` evaluates to ", ["1", "3", "0", "7"]),
    ("python", "In Python, `'abc'.upper()` returns ", ["'ABC'", "'abc'", "'cba'", "3"]),
    ("python", "In Python, `bool([])` evaluates to ", ["False", "True", "0", "None"]),
    ("python", "In Python, `sum([1, 2, 3, 4])` evaluates to ", ["10", "4", "24", "1"]),
    ("python", "In Python, `max([4, 9, 2, 7])` evaluates to ", ["9", "2", "4", "22"]),
    ("python", "In Python, `min([4, 9, 2, 7])` evaluates to ", ["2", "9", "4", "7"]),
    ("python", "In Python, `[1, 2] + [3, 4]` evaluates to ", ["[1, 2, 3, 4]", "[4, 6]", "10", "Error"]),
    ("python", "In Python, the keyword used to define a function is ", ["def", "func", "lambda_fn", "class"]),
    ("python", "In Python, `type(3.14)` is ", ["float", "int", "str", "list"]),
    ("python", "In Python, `'hello'[0]` evaluates to ", ["'h'", "'o'", "'e'", "5"]),
    ("python", "In Python, `list(range(3))` evaluates to ", ["[0, 1, 2]", "[1, 2, 3]", "[0, 1, 2, 3]", "[3]"]),
    ("python", "In Python, `sorted([3, 1, 2])` returns ", ["[1, 2, 3]", "[3, 2, 1]", "[3, 1, 2]", "6"]),
    ("python", "In Python, `True and False` evaluates to ", ["False", "True", "None", "1"]),
]

def score_continuation(m, prompt_ids, cont_ids):
    """Mean log-probability per byte of cont_ids given prompt_ids (fresh cache)."""
    full = prompt_ids + cont_ids
    with torch.no_grad():
        caches = m.empty_caches()
        x = torch.tensor([full[:-1]], dtype=torch.long, device=dev)
        with amp(dev):
            lg, _ = m(x, caches=caches, pos_offset=0)
        lp = torch.log_softmax(lg[0, len(prompt_ids)-1:, :].float(), dim=-1)
        scores = [float(lp[j, cont_ids[j]].item()) for j in range(len(cont_ids))]
    return sum(scores) / len(scores)

def gen_short(m, prompt_str, max_new=10):
    ids = tok.encode(prompt_str).ids
    with torch.no_grad():
        caches = m.empty_caches()
        cur = torch.tensor([ids], dtype=torch.long, device=dev)
        off = 0
        out_ids = []
        dec = IncrementalByteDecoder()
        for _ in range(max_new):
            with amp(dev):
                lg, _ = m(cur, caches=caches, pos_offset=off)
            off += cur.shape[1]
            nxt = int(torch.argmax(lg[0, -1, :].float()).item())
            if nxt in (264, 10):
                break
            out_ids.append(nxt)
            cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
    return "".join(dec.step(x) for x in out_ids) + dec.finish()

def eval_model(label, wpath):
    t0 = time.time()
    m, _ = load_recur(str(wpath), device=dev, read_only=True)
    m.eval()

    # Part A: 200 3-shot arithmetic
    math_tasks = build_math_200()
    by_op = {k: [0, 0] for k in ("add", "sub", "mul", "div")}
    by_lang = {"sv": [0, 0], "en": [0, 0]}
    correct_m = 0
    for op, lang, expr, ans in math_tasks:
        p = (SHOTS_SV + f"Beräkna {expr}.\nSvar: ") if lang == "sv" else (SHOTS_EN + f"Calculate {expr}.\nAnswer: ")
        g = gen_short(m, p, max_new=10)
        nums = re.findall(r"-?\d+", g)
        ok = bool(nums) and nums[0] == ans
        if ok:
            correct_m += 1
            by_op[op][0] += 1
            by_lang[lang][0] += 1
        by_op[op][1] += 1
        by_lang[lang][1] += 1

    # Part B: 48 4-way logprob forced-choice
    mc_by_cat = {k: [0, 0, []] for k in ("sv_fact", "en_fact", "python")}
    mc_correct = 0
    all_margins = []
    for cat, prompt, choices in MC_TASKS:
        pids = tok.encode(prompt).ids
        scs = [score_continuation(m, pids, tok.encode(c).ids) for c in choices]
        best_dist = max(scs[1:])
        margin = scs[0] - best_dist
        ok = scs[0] > best_dist
        if ok:
            mc_correct += 1
            mc_by_cat[cat][0] += 1
        mc_by_cat[cat][1] += 1
        mc_by_cat[cat][2].append(margin)
        all_margins.append(margin)

    del m
    torch.cuda.empty_cache()
    dt = round(time.time() - t0, 1)
    res = {
        "sec": dt,
        "math_200": {
            "correct": correct_m,
            "total": len(math_tasks),
            "acc_pct": round(100.0 * correct_m / len(math_tasks), 2),
            "by_op": {k: f"{v[0]}/{v[1]} ({100*v[0]/v[1]:.0f}%)" for k, v in by_op.items()},
            "by_lang": {k: f"{v[0]}/{v[1]} ({100*v[0]/v[1]:.0f}%)" for k, v in by_lang.items()},
        },
        "mc_48_logprob": {
            "correct": mc_correct,
            "total": len(MC_TASKS),
            "acc_pct": round(100.0 * mc_correct / len(MC_TASKS), 2),
            "chance_pct": 25.0,
            "mean_margin": round(sum(all_margins) / len(all_margins), 4),
            "by_cat": {
                k: {
                    "score": f"{v[0]}/{v[1]} ({100*v[0]/v[1]:.1f}%)",
                    "mean_margin": round(sum(v[2]) / len(v[2]), 4),
                }
                for k, v in mc_by_cat.items()
            },
        },
    }
    print(f"\n=== {label} ({dt}s) ===", flush=True)
    print(f"  Math 200 (3-shot): {correct_m}/200 ({res['math_200']['acc_pct']}%) | ops={res['math_200']['by_op']} | lang={res['math_200']['by_lang']}", flush=True)
    print(f"  MC 48 (4-way logprob, chance=25%): {mc_correct}/48 ({res['mc_48_logprob']['acc_pct']}%, margin={res['mc_48_logprob']['mean_margin']:+.4f})", flush=True)
    for k, v in res["mc_48_logprob"]["by_cat"].items():
        print(f"    {k:8s}: {v['score']} | margin={v['mean_margin']:+.4f}", flush=True)
    return res

def main():
    out = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": {}}
    for label, wpath in [
        ("R4a_720", ROOT / "base_weights_r4_fresh_720"),
        ("s1_v230_12k", ROOT / "s1_m5_jitter20" / "weights"),
    ]:
        out["models"][label] = eval_model(label, wpath)
    Path(ROOT / "skolprov_v2_results_20261217.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("\nSAVED skolprov_v2_results_20261217.json", flush=True)

if __name__ == "__main__":
    main()
