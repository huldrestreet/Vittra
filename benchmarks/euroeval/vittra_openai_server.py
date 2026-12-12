#!/usr/bin/env python3
"""Minimal local OpenAI-compatible HTTP server for benchmarking Vittra with EuroEval.

100% read-only (`read_only=True`, no weight updates, binds only to 127.0.0.1).
Uses only Python stdlib (`http.server`) + PyTorch + `minagi` so it runs inside
any existing Vittra venv without installing FastAPI/uvicorn.

Usage:
  # Verify HTTP endpoints & OpenAI response schema without GPU/weights:
  python3 benchmarks/euroeval/vittra_openai_server.py --self-test

  # Serve a sealed checkpoint read-only for EuroEval:
  python3 benchmarks/euroeval/vittra_openai_server.py \
      --weights-dir /path/to/archive-runda4-final \
      --model-name vittra-r4 \
      --device cuda --port 8789

  # In a separate venv with `euroeval` installed:
  euroeval --model vittra-r4 \
      --api-base http://127.0.0.1:8789/v1 \
      --generative-type base --language sv \
      --dataset scala-sv swerec skolprov swedish-facts winogrande-sv
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


SPECIAL_ID_MAP = {
    256: "<think>",
    257: "</think>",
    258: "<user>",
    259: "</user>",
    260: "<bot>",
    261: "</bot>",
    262: "<g>",
    263: "</g>",
    264: "<|endoftext|>",
}
EOT_TOKEN_ID = 264


def _byte_to_str(b: int) -> str:
    """Decode a single token ID (0..255 bytes or 256..264 specials) into a JSON-safe string."""
    if b in SPECIAL_ID_MAP:
        return SPECIAL_ID_MAP[b]
    if 0 <= b < 256:
        try:
            return bytes([b]).decode("utf-8")
        except UnicodeDecodeError:
            return f"<0x{b:02x}>"
    return f"<tok:{b}>"


def _apply_stop(text: str, stops: list[str]) -> tuple[str, str]:
    """Trim text at the earliest stop sequence; return (trimmed, finish_reason)."""
    best_idx = None
    for s in stops:
        if not s:
            continue
        idx = text.find(s)
        if idx != -1 and (best_idx is None or idx < best_idx):
            best_idx = idx
    if best_idx is not None:
        return text[:best_idx], "stop"
    return text, "length"


class MockBackend:
    """Deterministic in-memory byte backend for --self-test (no GPU/weights needed)."""

    def __init__(self, model_name: str = "vittra-mock") -> None:
        self.model_name = model_name

    def complete(
        self,
        prompt: str,
        max_tokens: int = 32,
        temperature: float = 0.0,
        stop: list[str] | None = None,
        top_logprobs: int = 0,
    ) -> dict[str, Any]:
        del temperature
        reply = "a\nExtra text that should be stopped."
        stops = stop or []
        raw_bytes = reply.encode("utf-8")[: max(1, max_tokens)]
        tokens_out: list[str] = []
        token_logprobs: list[float] = []
        top_lp_list: list[dict[str, float]] = []

        buf = bytearray()
        finish_reason = "length"
        for b in raw_bytes:
            buf.append(b)
            ch = _byte_to_str(b)
            tokens_out.append(ch)
            token_logprobs.append(-0.05)
            if top_logprobs > 0:
                alts = {ch: -0.05}
                for alt_b in (ord("b"), ord("c"), ord("d"), ord("e"), ord("f"), ord("g"), ord("h"), ord(" ")):
                    alt_ch = _byte_to_str(alt_b)
                    if alt_ch not in alts and len(alts) < top_logprobs:
                        alts[alt_ch] = -2.5 - 0.1 * len(alts)
                top_lp_list.append(alts)
            decoded = buf.decode("utf-8", errors="replace")
            trimmed, fr = _apply_stop(decoded, stops)
            if fr == "stop":
                return {
                    "text": trimmed,
                    "finish_reason": "stop",
                    "prompt_tokens": len(prompt.encode("utf-8")),
                    "completion_tokens": len(tokens_out),
                    "tokens": tokens_out,
                    "token_logprobs": token_logprobs,
                    "top_logprobs": top_lp_list,
                }
        return {
            "text": buf.decode("utf-8", errors="replace"),
            "finish_reason": finish_reason,
            "prompt_tokens": len(prompt.encode("utf-8")),
            "completion_tokens": len(tokens_out),
            "tokens": tokens_out,
            "token_logprobs": token_logprobs,
            "top_logprobs": top_lp_list,
        }


class VittraBackend:
    """Read-only wrapper around `minagi.recur.load_any` with byte-level logprobs."""

    def __init__(
        self,
        weights_dir: Path,
        model_name: str,
        device: str = "cuda",
        max_ctx: int | None = None,
    ) -> None:
        sys.path.insert(0, str(REPO_ROOT))
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore
        from minagi.precision import amp  # type: ignore
        from minagi.recur import load_any  # type: ignore
        from minagi.tokenizer import ByteTokenizer  # type: ignore

        self.torch = torch
        self.F = F
        self.amp = amp
        self.model_name = model_name
        self.dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.model, _ = load_any(str(weights_dir), self.dev, read_only=True)
        self.model.eval()
        self.tok = ByteTokenizer()
        self.max_ctx = int(max_ctx or self.model.cfg.block)
        self.lock = threading.Lock()
        print(
            f"[vittra-euroeval] loaded {weights_dir} as {model_name!r} on {self.dev} "
            f"(read_only=True, max_ctx={self.max_ctx})",
            file=sys.stderr,
        )

    def complete(
        self,
        prompt: str,
        max_tokens: int = 32,
        temperature: float = 0.0,
        stop: list[str] | None = None,
        top_logprobs: int = 0,
    ) -> dict[str, Any]:
        torch = self.torch
        F = self.F
        stops = stop or []
        ids = self.tok.encode(prompt).ids
        if not ids:
            ids = [ord("\n")]
        ids = ids[-self.max_ctx :]
        prompt_tokens = len(ids)

        with self.lock, torch.no_grad():
            caches = self.model.empty_caches()
            cur = torch.tensor([ids], dtype=torch.long, device=self.dev)
            offset = 0
            out_ids: list[int] = []
            tokens_out: list[str] = []
            token_logprobs: list[float] = []
            top_lp_list: list[dict[str, float]] = []
            finish_reason = "length"
            block = int(self.model.cfg.block)

            for _ in range(max(1, int(max_tokens))):
                if offset + cur.shape[1] > block:
                    caches = self.model.empty_caches()
                    keep = (ids + out_ids)[-(block // 2) :]
                    cur = torch.tensor([keep], dtype=torch.long, device=self.dev)
                    offset = 0
                with self.amp(self.dev):
                    logits, _ = self.model(cur, caches=caches, pos_offset=offset)
                offset += cur.shape[1]
                last_logits = logits[0, -1, :].float()
                lp = F.log_softmax(last_logits, dim=-1)

                if temperature and temperature > 0.0:
                    probs = F.softmax(last_logits / float(temperature), dim=-1)
                    nxt_id = int(torch.multinomial(probs, num_samples=1).item())
                else:
                    nxt_id = int(torch.argmax(last_logits).item())

                ch = _byte_to_str(nxt_id)
                tokens_out.append(ch)
                token_logprobs.append(float(lp[nxt_id].item()))

                if top_logprobs > 0:
                    k = min(int(top_logprobs), int(lp.shape[0]))
                    vals, idxs = torch.topk(lp, k)
                    top_lp_list.append(
                        {_byte_to_str(int(i.item())): float(v.item()) for v, i in zip(vals, idxs)}
                    )

                if nxt_id == EOT_TOKEN_ID:
                    finish_reason = "stop"
                    return {
                        "text": self.tok.decode(out_ids),
                        "finish_reason": finish_reason,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": len(tokens_out),
                        "tokens": tokens_out,
                        "token_logprobs": token_logprobs,
                        "top_logprobs": top_lp_list,
                    }

                out_ids.append(nxt_id)
                decoded = self.tok.decode(out_ids)
                trimmed, fr = _apply_stop(decoded, stops)
                if fr == "stop":
                    finish_reason = "stop"
                    return {
                        "text": trimmed,
                        "finish_reason": finish_reason,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": len(tokens_out),
                        "tokens": tokens_out,
                        "token_logprobs": token_logprobs,
                        "top_logprobs": top_lp_list,
                    }

                cur = torch.tensor([[nxt_id]], dtype=torch.long, device=self.dev)

        return {
            "text": self.tok.decode(out_ids),
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": len(tokens_out),
            "tokens": tokens_out,
            "token_logprobs": token_logprobs,
            "top_logprobs": top_lp_list,
        }


def make_handler(backend: Any):
    class OpenAIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # quiet by default

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": backend.model_name,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "vittra-local",
                            }
                        ],
                    },
                )
                return
            if self.path.rstrip("/") == "/health":
                self._send_json(200, {"status": "ok", "model": backend.model_name})
                return
            self._send_json(404, {"error": {"message": f"Unknown path: {self.path}"}})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
                return

            stop = req.get("stop")
            if isinstance(stop, str):
                stops = [stop]
            elif isinstance(stop, list):
                stops = [str(s) for s in stop if s]
            else:
                stops = []

            max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 32)
            temperature = float(req.get("temperature") or 0.0)
            now = int(time.time())
            path = self.path.rstrip("/")

            if path in ("/v1/completions", "/completions"):
                prompt = req.get("prompt", "")
                if isinstance(prompt, list):
                    prompt = prompt[0] if prompt else ""
                raw_lp = req.get("logprobs")
                raw_top = req.get("top_logprobs")
                if isinstance(raw_lp, bool):
                    lp_n = int(raw_top or 5) if raw_lp else 0
                elif raw_lp is not None:
                    lp_n = max(int(raw_lp), int(raw_top or 0))
                else:
                    lp_n = int(raw_top or 0)
                res = backend.complete(
                    prompt=str(prompt),
                    max_tokens=max_tokens,
                    temperature=temperature,
                    stop=stops,
                    top_logprobs=lp_n,
                )
                choice: dict[str, Any] = {
                    "index": 0,
                    "text": res["text"],
                    "finish_reason": res["finish_reason"],
                    "logprobs": None,
                }
                if lp_n > 0:
                    choice["logprobs"] = {
                        "tokens": res["tokens"],
                        "token_logprobs": res["token_logprobs"],
                        "top_logprobs": res["top_logprobs"],
                        "text_offset": list(range(len(res["tokens"]))),
                    }
                self._send_json(
                    200,
                    {
                        "id": f"cmpl-vittra-{now}",
                        "object": "text_completion",
                        "created": now,
                        "model": backend.model_name,
                        "choices": [choice],
                        "usage": {
                            "prompt_tokens": res["prompt_tokens"],
                            "completion_tokens": res["completion_tokens"],
                            "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                        },
                    },
                )
                return

            if path in ("/v1/chat/completions", "/chat/completions"):
                msgs = req.get("messages") or []
                parts = []
                for m in msgs:
                    role = m.get("role", "user")
                    content = m.get("content", "")
                    if role == "assistant":
                        parts.append(f"<bot>{content}</bot>")
                    else:
                        parts.append(f"<user>{content}</user>")
                prompt = "\n".join(parts) + "\n<bot>"
                want_lp = bool(req.get("logprobs"))
                top_lp = int(req.get("top_logprobs") or (5 if want_lp else 0))
                res = backend.complete(
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    stop=stops + ["</bot>"],
                    top_logprobs=top_lp,
                )
                choice = {
                    "index": 0,
                    "message": {"role": "assistant", "content": res["text"]},
                    "finish_reason": res["finish_reason"],
                    "logprobs": None,
                }
                if want_lp:
                    choice["logprobs"] = {
                        "content": [
                            {
                                "token": tok,
                                "logprob": lp_v,
                                "top_logprobs": [
                                    {"token": k, "logprob": v} for k, v in top_d.items()
                                ],
                            }
                            for tok, lp_v, top_d in zip(
                                res["tokens"], res["token_logprobs"], res["top_logprobs"]
                            )
                        ]
                    }
                self._send_json(
                    200,
                    {
                        "id": f"chatcmpl-vittra-{now}",
                        "object": "chat.completion",
                        "created": now,
                        "model": backend.model_name,
                        "choices": [choice],
                        "usage": {
                            "prompt_tokens": res["prompt_tokens"],
                            "completion_tokens": res["completion_tokens"],
                            "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                        },
                    },
                )
                return

            self._send_json(404, {"error": {"message": f"Unknown path: {self.path}"}})

    return OpenAIHandler


def run_self_test() -> int:
    backend = MockBackend("vittra-mock")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(backend))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/v1/models", timeout=5) as resp:
            models = json.loads(resp.read().decode("utf-8"))
        assert models["data"][0]["id"] == "vittra-mock", models

        req1 = urllib.request.Request(
            f"{base}/v1/completions",
            data=json.dumps(
                {"model": "vittra-mock", "prompt": "Fråga: 2+2?\nSvar: ", "max_tokens": 16, "stop": ["\n"], "logprobs": 4}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req1, timeout=5) as resp:
            c = json.loads(resp.read().decode("utf-8"))
        ch = c["choices"][0]
        assert ch["text"] == "a", ch
        assert ch["finish_reason"] == "stop", ch
        assert len(ch["logprobs"]["top_logprobs"][0]) == 4, ch["logprobs"]

        req2 = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "vittra-mock",
                    "messages": [{"role": "user", "content": "Hej"}],
                    "max_tokens": 16,
                    "stop": ["\n"],
                    "logprobs": True,
                    "top_logprobs": 3,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req2, timeout=5) as resp:
            cc = json.loads(resp.read().decode("utf-8"))
        cch = cc["choices"][0]
        assert cch["message"]["content"] == "a", cch
        assert len(cch["logprobs"]["content"][0]["top_logprobs"]) == 3, cch["logprobs"]

        # EuroEval /v1/completions pattern: logprobs=True + top_logprobs=8
        req1b = urllib.request.Request(
            f"{base}/v1/completions",
            data=json.dumps(
                {
                    "model": "vittra-mock",
                    "prompt": "Fråga: 2+2?\nSvar: ",
                    "max_tokens": 16,
                    "stop": ["\n"],
                    "logprobs": True,
                    "top_logprobs": 8,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req1b, timeout=5) as resp:
            c1b = json.loads(resp.read().decode("utf-8"))
        ch1b = c1b["choices"][0]
        assert len(ch1b["logprobs"]["top_logprobs"][0]) == 8, ch1b["logprobs"]

        # Special tokens (256..264) and Swedish UTF-8 decoding safety
        assert _byte_to_str(256) == "<think>"
        assert _byte_to_str(264) == "<|endoftext|>"
        sys.path.insert(0, str(REPO_ROOT))
        from minagi.tokenizer import ByteTokenizer  # type: ignore

        bt = ByteTokenizer()
        assert bt.decode([256, *list("åäö".encode("utf-8")), 257]) == "<think>åäö</think>"

        print("EuroEval OpenAI server self-test PASS: /v1/models, /v1/completions (int + bool/top_logprobs=8), /v1/chat/completions, special tokens 256..264 + UTF-8")
        return 0
    finally:
        srv.shutdown()
        srv.server_close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only OpenAI-compatible server for Vittra + EuroEval")
    ap.add_argument("--self-test", action="store_true", help="Run HTTP schema self-test with mock backend")
    ap.add_argument("--weights-dir", type=Path, default=None, help="Path to sealed Vittra weights directory")
    ap.add_argument("--model-name", default="vittra-local")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-ctx", type=int, default=None)
    ap.add_argument("--port", type=int, default=8789)
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.weights_dir:
        print("Pass --self-test or --weights-dir <checkpoint_dir>", file=sys.stderr)
        return 2

    backend = VittraBackend(
        weights_dir=args.weights_dir,
        model_name=args.model_name,
        device=args.device,
        max_ctx=args.max_ctx,
    )
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(backend))
    print(f"[vittra-euroeval] listening on http://127.0.0.1:{args.port}/v1 (Ctrl+C to stop)", file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
