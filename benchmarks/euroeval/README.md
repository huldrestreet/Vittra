# EuroEval Bridge for Vittra

Minimal, read-only local OpenAI-compatible HTTP server (`vittra_openai_server.py`) that exposes any sealed Vittra checkpoint (`read_only=True`) to the official [EuroEval](https://euroeval.com) benchmark suite (formerly ScandEval) for independent Swedish task evaluation.

## Self-test (no GPU required)

```bash
python3 benchmarks/euroeval/vittra_openai_server.py --self-test
```

## Running EuroEval against a sealed checkpoint

1. Start the local read-only server inside your Vittra environment:
   ```bash
   python3 benchmarks/euroeval/vittra_openai_server.py \
       --weights-dir /path/to/archive-runda4-final \
       --model-name vittra-r4 \
       --device cuda --port 8789
   ```
2. In a separate venv with `euroeval` installed (`pip install euroeval`), run the Swedish fast suite:
   ```bash
   euroeval \
       --model vittra-r4 \
       --api-base http://127.0.0.1:8789/v1 \
       --generative-type base \
       --language sv \
       --dataset scala-sv swerec skolprov swedish-facts winogrande-sv
   ```

> **Note on `swedn`:** Round 3 included a tiny filtered slice (`0.8%`) of `swedn.txt`. Run substring overlap verification before reporting `swedn` as strictly out-of-distribution. None of the EuroEval datasets are permitted in training corpora from R5 onward.
