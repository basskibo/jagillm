# JagiLLM

Personal LLM research project, two separate tracks:

- **Track A, JagiLLM-50M**: a small decoder-only Transformer written from scratch in PyTorch (educational).
- **Track B, JagiLLM-Coder**: an open-weight model + RAG + LoRA, narrow and fast: excellent at my own daily stack, nothing general. See [docs/requirements.md](docs/requirements.md).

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

## Milestone 1: character-level GPT (`ml/charlm/`)

```bash
mkdir -p data/tinyshakespeare
curl -sSfL -o data/tinyshakespeare/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python -m pytest -q                                 # causal mask, attention, init, overfit checks
python -m ml.charlm.train                           # ~1.8M params, 3000 steps, ~35 min on CPU
python -m ml.charlm.generate --prompt "ROMEO:"
```

| File | What it does |
|---|---|
| `data.py` | char tokenizer, 90/10 split by position, random next-char batches |
| `model.py` | GPT written by hand: embeddings, causal self-attention, MLP, pre-norm residual blocks |
| `train.py` | AdamW, warm-up + cosine LR, grad clipping, val loss, best checkpoint, `--resume`, `log.csv` |
| `generate.py` | autoregressive sampling with temperature / top-k |
