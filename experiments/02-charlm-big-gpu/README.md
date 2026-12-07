# Experiment 02: the `big` preset on a free Kaggle T4

`python -m ml.charlm.train --preset big` via [notebooks/kaggle_charlm_big.ipynb](../../notebooks/kaggle_charlm_big.ipynb),
commit c0fb02b. Tesla T4, float16 + GradScaler, 6 layers x 384, ctx 256, dropout 0.2, 10.77M params,
batch 64, 5,000 steps.

| | CPU (exp 01, 1.8M params) | Kaggle T4 (10.8M params) |
|---|---|---|
| Speed | ~2,200 tokens/s (big preset) | **~97,600 tokens/s (~45x)** |
| 5,000 steps | ~11 h (estimated) | **15.5 min** |
| Best val loss | 1.475 (ctx 256 run) | **1.457 at step 2,000** |
| Final train / val | | 0.617 / 1.705 (gap +1.09) |

Takeaways:
- The bigger model learns much faster per step (val 1.54 at step 1,000 vs 1.71 for the small one).
- It peaks at step 2,000 and then **overfits hard**: train keeps falling to 0.62, val climbs back to 1.70.
  1 MB of text is ~2.5 passes over the data by step 2,000; after that the model memorises.
- The checkpoint keeps the best-val model, so the saved weights are the step-2,000 ones.
- 60% of the run (steps 2,000-5,000) was wasted GPU time. Next: early stopping (stop when val hasn't
  improved for N evals), and/or more data.

The checkpoint (129 MB) stayed on Kaggle (Output tab of version 2); `log.csv` and `samples.txt` were copied
from the run log.

Follow-up: added early stopping (`--patience`, on by default in the `big` preset with patience 4 = 1,000
steps). Replaying this run's val losses, it would have stopped at step 3,000 and kept the step-2,000 weights.
