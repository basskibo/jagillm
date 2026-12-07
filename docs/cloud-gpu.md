# Training on a GPU

First GPU job: the `big` char-level preset (6 layers, dim 384, ctx 256, 10.7M params, 5,000 steps).
On the local CPU it runs at ~2,000 tokens/s, so ~11 hours (that's the overnight fallback).

Order of preference: **Kaggle (free)** -> local CPU overnight (free, slow) -> RunPod (paid, fastest).

## Kaggle Notebooks (free)

Free NVIDIA T4 (16 GB), about 30 GPU hours a week (your quota is shown in Kaggle's settings),
sessions up to 12 hours. The T4 has no bfloat16, so `train.py` switches to float16 + GradScaler on its own.

One-time:
1. Create a Kaggle account and verify your phone number (needed for GPU and internet in notebooks).

Each run:
1. Kaggle -> Create -> New Notebook -> File -> Import Notebook -> upload
   [`notebooks/kaggle_charlm_big.ipynb`](../notebooks/kaggle_charlm_big.ipynb) (or paste its GitHub URL).
2. Right panel, Settings: **Accelerator: GPU T4 x2**, **Internet: On**.
3. **Run all**. Up to ~16 minutes; early stopping usually ends it sooner.
4. Output tab: download `charlm-big/` (`log.csv`, `ckpt.pt`, `samples.txt`) into `artifacts/charlm-big-kaggle/`.
5. Stop the session (it also stops by itself when idle).

# Training on a rented GPU (RunPod)

## Cost (checked 2026-12-07, third-party trackers; confirm on runpod.io before renting)

| GPU | RunPod Community Cloud | Notes |
|---|---|---|
| RTX 4090 24 GB | ~$0.34/h | plenty for this model; billed per second |

A whole session (setup + training + copying results back) should be well under an hour, so well under $0.50.
**The pod bills while it exists, training or not. Terminate it when done.**

## One-time setup (you do this, in the browser)

1. Create an account on runpod.io and add the minimum credit.
2. Settings -> SSH Public Keys: paste your public key (`cat ~/.ssh/id_rsa.pub` on this machine).

## Each run

1. **Deploy a pod**: Pods -> Deploy -> Community Cloud -> RTX 4090 -> template "RunPod PyTorch" (has
   PyTorch + CUDA). Container disk 20 GB is enough. Deploy.
2. **Connect**: the pod's Connect tab shows an SSH command (`ssh root@<ip> -p <port> -i ~/.ssh/id_rsa`).
3. **On the pod**:

   ```bash
   nvidia-smi                                   # confirm the GPU
   git clone https://github.com/basskibo/jagillm.git && cd jagillm
   python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   pip install numpy pytest                     # torch is already in the image
   mkdir -p data/tinyshakespeare
   curl -sSfL -o data/tinyshakespeare/input.txt \
     https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
   python -m pytest -q                          # same tests as locally, now on the GPU box
   python -m ml.charlm.train --preset big --compile --out artifacts/charlm-big | tee artifacts/charlm-big.log
   ```

4. **Copy the results home** (from the local machine):

   ```bash
   scp -P <port> -r root@<ip>:jagillm/artifacts/charlm-big artifacts/
   ```

5. **Terminate the pod** in the RunPod UI (Stop keeps billing for the disk; Terminate ends it).

## What to compare

Baseline on CPU: val 1.491 (1.8M params). nanoGPT reports ~1.47 for this config; anything around
1.45–1.50 means the setup works. Then generate samples locally:

```bash
python -m ml.charlm.generate --ckpt artifacts/charlm-big/ckpt.pt --prompt "ROMEO:" --temperature 0.8
```
