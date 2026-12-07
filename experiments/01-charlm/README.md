# Experiment 01: character-level GPT on tinyshakespeare

Model: `ml/charlm`, 4 layers, dim 192, 4 heads, 1.8M params. 3,000 steps, batch 32, AdamW lr 2e-3
(warm-up 100, cosine to 10%), grad clip 1.0. CPU (Core Ultra 7 265T), machine partly busy with other work.

| Run | Command | Best val loss | Final train | Gap |
|---|---|---|---|---|
| baseline | `python -m ml.charlm.train` | 1.4905 | 1.2814 | +0.21 |
| dropout 0.2 | `python -m ml.charlm.train --dropout 0.2 --out artifacts/charlm-drop02` | 1.5654 | 1.3689 | +0.20 |
| context 256 | `python -m ml.charlm.train --ctx 256 --out artifacts/charlm-ctx256` | 1.4751 | 1.1869 | +0.29 |

Takeaways:
- More steps would not help much: val improved 0.01 in the last 500 steps while the gap kept growing.
- Dropout 0.2 hurt: the model is capacity-limited, so regularisation cost more than it saved.
- Context 256 helped slightly, but each step also saw 2x the characters (32x256 vs 32x128), so it is not a clean one-variable comparison.
- Next lever: a bigger model (e.g. 6 layers, dim 384, ctx 256, dropout 0.2, ~10.7M params). Too slow for this CPU (~15 h), so it's the first cloud GPU job.

The CSVs are the `log.csv` files written by `train.py` (val measured every 250 steps on 20 fixed batches).
