# Experiment 06: modern GPT on TinyStories (Kaggle T4)

Kaggle notebook `jagillm_gpt_tinystories`, version 3, commit 0d9a49f, Tesla T4, float16 + GradScaler.

| | |
|---|---|
| Tokenizer | own byte-level BPE, 4,096 tokens, trained on 20M chars ([tokenizers/tinystories-4096.json](../../tokenizers/tinystories-4096.json)), 4.07 chars/token |
| Data | TinyStories V2 (CDLA-Sharing-1.0): 2.72M stories, 543M train tokens, 5.5M val tokens |
| Model | `base` preset: 8 layers x 512, 8 heads, ctx 512, RoPE + RMSNorm + SwiGLU, tied embeddings, **27.8M params** |
| Training | 12,207 steps x 16,384 tokens = 200M tokens (0.37 epochs), AdamW lr 8e-4, warm-up 1,000, cosine |
| Speed | ~41,500 tokens/s on the T4; training 84 min, data prep 4 min (the run waited ~3 h in Kaggle's GPU queue first) |
| Result | **val loss 1.2506** (train 1.2533, gap -0.003) |

Takeaways:
- No overfitting at all: each story is seen at most once (0.37 epochs), so validation tracks training exactly.
  Compare experiment 02, where 1 MB of Shakespeare was memorised after ~2.5 passes.
- Loss was still falling at the end (-0.004 over the last 500 steps), so more tokens would help;
  the full dataset is 543M tokens.
- The model writes coherent short stories with a beginning, middle and end, consistent names and
  dialogue, and even a "moral of the story" line. Weak spots: occasional odd word choices ("a wealthy
  boy", "we should delay playing") and repetition ("fun things, like big animals and fun things").
- Losses here are per BPE token (~4 chars), not per character, so 1.25 is not directly comparable with the
  char-level runs (1.46-1.49 per char on a different dataset).

The checkpoint (334 MB, incl. optimizer state) stayed on Kaggle (Output tab of version 3).
