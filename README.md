# JagiLLM

Personal LLM research project, two separate tracks:

- **Track A, JagiLLM-50M**: a small decoder-only Transformer written from scratch in PyTorch (educational).
- **Track B, JagiLLM-Coder**: an open-weight model + RAG + LoRA, specialised in Node/TS/React (practical).

## Setup (CPU, Ubuntu)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy
python scripts/check_env.py
python scripts/bench_cpu.py
```

The CPU index avoids downloading several GB of CUDA libraries this machine can't use.

`data/`, `artifacts/` and checkpoints are git-ignored. Never commit weights, datasets or secrets.
