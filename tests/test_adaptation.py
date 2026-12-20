"""
Adaptation trace tests covering both the default whitespace-safe 4-gram
continuation trace (`adapt_mode="ngram4_ws"`, default since 2026-12-20) and
the legacy single-byte trace (`adapt_mode="byte"`).
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from minagi.decode import pick_next  # noqa: E402

V = 265
A, B, C, D, SP = 65, 66, 67, 68, 32
ok = True


def check(name, cond, detail=""):
    global ok
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    ok = ok and cond


def pick(logits, prev, **kw):
    return int(pick_next(logits, prev, **kw)[0, 0])


# --- 1. Default mode: ngram4_ws ---
lg = torch.zeros(1, V)
lg[0, A] = 1.0
lg[0, D] = 0.2

check("off by default (adapt_strength=0.0) repeats",
      pick(lg, torch.tensor([[A, B, C, A, A, B, C]]), adapt_strength=0.0) == A)

# Single byte in a new 3-gram context is NOT penalised (protects code/math digits)
check("ngram4_ws leaves single byte untouched in new context",
      pick(lg, torch.tensor([[B, C, D, A]]), adapt_strength=2.5) == A)

# Exact 3-gram repeat IS suppressed
rep4 = torch.tensor([[B, C, D, A, B, C, D]])
check("ngram4_ws breaks exact 4-gram continuation repeat",
      pick(lg, rep4, adapt_strength=2.5) != A)

# Pure whitespace indentation ("    ") is NEVER penalised
lg_ws = torch.zeros(1, V)
lg_ws[0, SP] = 1.0
lg_ws[0, C] = 0.9
prev_ws = torch.tensor([[SP, SP, SP, SP, SP, SP, SP]])
check("ngram4_ws never penalises Python whitespace indentation",
      pick(lg_ws, prev_ws, adapt_strength=2.5) == SP)

# Tight loop is crushed even against a strong logit preference
loop4 = torch.tensor([[A, B, C, D] * 8])
lgl = torch.zeros(1, V)
lgl[0, A] = 5.0
lgl[0, C] = 0.0
check("ngram4_ws crushes tight loop against 5-logit preference",
      pick(lgl, loop4, adapt_strength=2.5) != A)

# Deterministic
outs = {pick(lgl, loop4, adapt_strength=2.5) for _ in range(8)}
check("ngram4_ws is deterministic", len(outs) == 1, f"{outs}")

# Batch rows do not leak between each other
lgb = torch.zeros(2, V)
lgb[:, A] = 1.0
prevb = torch.tensor([[B, C, D, A, B, C, D], [C, C, C, C, C, C, C]])
outb = pick_next(lgb, prevb, adapt_strength=2.5)
check("ngram4_ws batch rows keep isolated traces",
      int(outb[0, 0]) != A and int(outb[1, 0]) == A,
      f"{int(outb[0, 0])}, {int(outb[1, 0])}")

# --- 2. Legacy mode: byte ---
check("legacy byte mode suppresses character just used",
      pick(lg, torch.tensor([[A]]), adapt_strength=2.5, adapt_mode="byte") != A)

far = torch.tensor([[A] + [B] * 30])
check("legacy byte mode frees character used 30 back",
      pick(lg, far, adapt_strength=2.5, adapt_mode="byte") == A,
      f"trace {0.88**30:.4f}")

loop2 = torch.tensor([[A, B] * 12])
check("legacy byte mode breaks tight 2-char loop",
      pick(lgl, loop2, adapt_strength=2.5, adapt_mode="byte") != A)

short = torch.tensor([[A, B, C]])
check("legacy byte mode window longer than history is harmless",
      pick(lg, short, adapt_strength=2.5, adapt_window=64, adapt_mode="byte")
      == pick(lg, short, adapt_strength=2.5, adapt_window=3, adapt_mode="byte"))

mid = torch.tensor([[A] + [B] * 10])
check("legacy byte mode shorter half-life forgets sooner",
      pick(lg, mid, adapt_strength=2.5, adapt_decay=0.5, adapt_mode="byte") == A
      and pick(lg, mid, adapt_strength=2.5, adapt_decay=0.99, adapt_mode="byte") != A)

print("\n  " + ("all adaptation tests pass" if ok else "FAILURES ABOVE"))
sys.exit(0 if ok else 1)
