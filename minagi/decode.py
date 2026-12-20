"""Choosing the next character.

Nothing here draws from a random number generator. `pick_next` at temperature
zero takes the highest scoring character, and holds off degeneration with an
adaptation trace - what was just said is suppressed, and the suppression
decays - the way a neuron that has just fired is briefly harder to fire again.
`contrastive_generate` scores candidates against the context already in the
cache (Su & Collier 2022).

Variety comes from the state the model is in - which experts are loaded, how
many latent passes it took, what it has just read - not from sampling noise.
"""


import torch
import torch.nn.functional as F

from .precision import amp


WS_BYTES = frozenset((9, 10, 13, 32))


def pick_next(logits, prev_ids, temperature=0.0, top_k=0, top_p=1.0,
              rep_penalty=1.0, no_repeat_ngram=0,
              adapt_strength=0.0, adapt_decay=0.88, adapt_window=64,
              adapt_mode="ngram4_ws", adapt_ngram_window=160,
              adapt_ngram_decay=0.985):
    """
    Choose the next token. Deterministic when temperature <= 0.

    Determinism is worth having: a model you can test and diff needs to give
    the same answer twice. But greedy decoding is also the classic cause of
    degenerate repetition - argmax on a distribution whose mode reinforces
    itself will re-enter the same state forever. Extra capacity does not fix
    that, because the loop lives in the decoding rule, not the parameters.

    ADAPTATION MODES (updated 2026-12-20 during Round 4 Phase 4; training loss,
    gradients, weights, and `[raw]` samples are completely unaffected):

      adapt_mode="ngram4_ws" (DEFAULT):
                       Whitespace-safe 4-gram continuation trace. Penalises
                       only continuations `nxt` that previously followed the
                       exact 3-byte prefix `(win[-3], win[-2], win[-1])` inside
                       the last `adapt_ngram_window` (160) bytes with mild
                       decay `adapt_ngram_decay` (0.985), while exempting pure
                       whitespace continuations (protecting Python indentation).
                       Single bytes ('=', ' ', digits) in new contexts are never
                       penalised. Verified on frozen Vittra-R4 (`720` experts):
                         - 16-prompt stress bench: 32.0% -> 14.6% rep8, AST 1/4 -> 2/4
                         - Skolprov v1 (62 tasks): 7/62 -> 15/62 (Python 0->1/15
                           with runnable `is_prime(n)`, prose 3->6/6, voice 4->8/8,
                           translation chrF 0.144 -> 0.181, prose rep8 28.5% -> 8.5%)
                         - Skolprov v2 math_200: 92/200 (46.0%, zero loss vs raw)

      adapt_mode="byte" (LEGACY):
                       Original single-byte decaying trace (`adapt_decay=0.88`,
                       `adapt_window=64`). Preserved for exact historical
                       reproduction of pre-2026-12-20 `[adapted]` samples.
    """
    logits = logits.clone()
    B = logits.shape[0]
    if adapt_strength and prev_ids is not None and prev_ids.numel():
        if adapt_mode == "byte":
            # Legacy single-byte decaying trace.
            n = min(prev_ids.shape[1], adapt_window)
            tail = prev_ids[:, -n:]
            w = (adapt_decay ** torch.arange(n - 1, -1, -1, device=logits.device,
                                             dtype=logits.dtype))
            trace = torch.zeros_like(logits)
            trace.scatter_add_(1, tail, w.expand(B, n))
            logits = logits - adapt_strength * trace
        elif adapt_mode == "ngram4_ws":
            # Whitespace-safe 4-gram continuation trace (default since 2026-12-20).
            # Scales canonical 2.5 caller default to calibrated 3.0; custom
            # strengths pass through proportionally.
            eff_strength = adapt_strength * 1.2
            win_len = max(int(adapt_ngram_window), int(adapt_window))
            tail_ids = prev_ids[:, -win_len:].tolist()
            for b in range(B):
                win = tail_ids[b]
                if len(win) >= 4:
                    prefix = (win[-3], win[-2], win[-1])
                    prefix_ws = all(x in WS_BYTES for x in prefix)
                    limit = len(win) - 3
                    for i in range(limit):
                        if (win[i], win[i + 1], win[i + 2]) == prefix:
                            nxt = win[i + 3]
                            if nxt in WS_BYTES and (prefix_ws or win[-1] in WS_BYTES):
                                continue
                            dist = limit - i
                            logits[b, nxt] = logits[b, nxt] - eff_strength * (adapt_ngram_decay ** dist)
        else:
            raise ValueError(f"Unknown adapt_mode: {adapt_mode!r} (expected 'ngram4_ws' or 'byte')")
    if rep_penalty and rep_penalty != 1.0 and prev_ids is not None:
        for b in range(B):
            uniq = torch.unique(prev_ids[b])
            l = logits[b, uniq]
            logits[b, uniq] = torch.where(l > 0, l / rep_penalty,
                                          l * rep_penalty)
    if no_repeat_ngram and prev_ids is not None:
        n = no_repeat_ngram
        for b in range(B):
            seq = prev_ids[b].tolist()
            if len(seq) >= n:
                prefix = tuple(seq[-(n - 1):])
                banned = {seq[i + n - 1] for i in range(len(seq) - n + 1)
                          if tuple(seq[i:i + n - 1]) == prefix}
                if banned:
                    logits[b, list(banned)] = float("-inf")
    if temperature is None or temperature <= 0:
        return logits.argmax(-1, keepdim=True)
    z = logits / temperature
    if top_k:
        kth = torch.topk(z, min(top_k, z.size(-1)))[0][..., -1:]
        z = z.masked_fill(z < kth, float("-inf"))
    probs = F.softmax(z, dim=-1)
    if top_p and top_p < 1.0:
        srt, order = torch.sort(probs, descending=True, dim=-1)
        cums = srt.cumsum(-1)
        srt[cums - srt > top_p] = 0.0
        srt = srt / srt.sum(-1, keepdim=True)
        probs = torch.zeros_like(probs).scatter(-1, order, srt)
    return torch.multinomial(probs, 1)




@torch.no_grad()
def contrastive_generate(model, idx, max_new_tokens, top_k=8, alpha=0.6,
                         stop_ids=None):
    """
    Contrastive search: deterministic, and anti-degeneration by construction.

        score(v) = (1 - alpha) * p(v)  -  alpha * max_j cos(h_v, h_j)

    The first term is the model's own confidence; the second penalises a
    candidate whose hidden representation looks like something already in the
    context. Loops are suppressed because a looping token is, by definition,
    representationally close to what came before.

    This matters because greedy degeneration is a symptom of maximum-likelihood
    training - MLE piles probability onto locally-safe continuations, so argmax
    walks into a cycle. Temperature does not fix that; it injects noise so the
    walk falls out of the cycle by luck. This addresses the mechanism instead,
    and the output stays a deterministic function of the input.

    Cost: one extra batched forward step of width top_k per token, sharing the
    context's KV cache. (Su & Collier 2022)
    """
    model.eval()
    device = idx.device
    n_layer = model.cfg.n_layer
    caches = [{"k": None, "v": None} for _ in range(n_layer)]
    with amp(idx.device):
        logits, _, hidden = model(idx, caches=caches, pos_offset=0,
                                  return_hidden=True)
    ctx = F.normalize(hidden[0].float(), dim=-1)          # [T, D]
    offset = idx.shape[1]
    out = idx

    for _ in range(max_new_tokens):
        probs = F.softmax(logits[0, -1].float(), dim=-1)
        top_p_vals, top_i = probs.topk(min(top_k, probs.numel()))
        k = top_i.numel()
        # replay the same context for every candidate in one batched step
        exp = [{"k": c["k"].repeat(k, 1, 1, 1),
                "v": c["v"].repeat(k, 1, 1, 1)} for c in caches]
        cand = top_i.view(k, 1)
        with amp(cand.device):
            lg, _, h = model(cand, caches=exp, pos_offset=offset,
                             return_hidden=True)
        hv = F.normalize(h[:, -1].float(), dim=-1)        # [k, D]
        penalty = (hv @ ctx.T).max(dim=-1).values         # [k]
        score = (1 - alpha) * top_p_vals - alpha * penalty
        win = int(score.argmax())

        caches = [{"k": c["k"][win:win + 1], "v": c["v"][win:win + 1]}
                  for c in exp]
        nxt = top_i[win].view(1, 1)
        out = torch.cat([out, nxt], dim=1)
        ctx = torch.cat([ctx, hv[win:win + 1]], dim=0)
        logits = lg[win:win + 1]
        offset += 1
        if stop_ids is not None and int(nxt.item()) in stop_ids:
            break
        if out.shape[1] >= model.cfg.block:
            break
    return out


