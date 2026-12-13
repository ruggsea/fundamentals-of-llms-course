---
language: en
library_name: pytorch
tags:
  - gpt
  - causal-lm
  - from-scratch
  - course-assignment
datasets:
  - idealab-cs2/fundamentals-of-llms-training-data
---

# Small GPT (28M): cross-entropy vs. power-mean loss

Two small decoder-only language models trained from scratch for Assignment 1 of a
university course on the fundamentals of LLMs. They share everything (data, tokenizer,
architecture, seed, training budget) except the training loss:

| Folder | Training loss | Validation bits per byte (lower is better) |
|---|---|---|
| `baseline/` | mean per-token cross-entropy (p = 1) | **1.3404** |
| `variant/` | power mean of per-token losses, p = 2: `sqrt(mean(L²))` | 1.3872 |

These are small research and teaching models. They produce rough English text, not reliable facts,
and are not meant for any real-world use.

## The variant

The baseline minimises the mean of per-token losses. The variant minimises their power
mean, M_p = (mean L^p)^(1/p), with p = 2. A token's gradient weight then grows with its
loss (∝ L^(p−1)), so training pays more attention to the tokens the model currently gets
most wrong. Masked targets (-100) are excluded before the mean.

**Result:** p = 2 costs 0.047 bits per byte on average, 20–40× the seed-to-seed
difference (a second seed gave 1.3417 vs. 1.3897). It wins on the hardest 10% of tokens
and on its own objective (M₂ 4.07 vs. 4.18). It loses on easier tokens. The variant is
less confident overall. That helps where the baseline is confidently wrong and costs
everywhere else.

## Architecture

| | |
|---|---|
| Parameters | 27,795,968 (tied input and output embeddings) |
| Layers / heads / width | 8 / 8 / 512 |
| Context | 512 tokens |
| Vocabulary | 4,096 (byte-pair encoding, trained on the training split) |
| Blocks | pre-RMSNorm, causal self-attention with RoPE, SwiGLU feed-forward (hidden 1,408) |

## Training

| | |
|---|---|
| Data | [idealab-cs2/fundamentals-of-llms-training-data](https://huggingface.co/datasets/idealab-cs2/fundamentals-of-llms-training-data) (English web text selected from FineWeb), revision `9624da9`. 1.25% of documents held out for validation (hash-based split, disjoint from training) |
| Tokens | 500,006,912 (30,518 steps × 32 sequences × 512 tokens), ≈18 tokens per parameter |
| Optimiser | AdamW, peak learning rate 1e-3, 500 warmup steps, cosine decay to 10% of peak, weight decay 0.1, gradient clipping 1.0 |
| Precision / hardware | float32, one NVIDIA A40, about 3.6 h per model |
| Seed | 0 |

The checkpoints are the final step (30,518). Loss was still falling at the end, so the
models are not converged.

## Files

Each of `baseline/` and `variant/` contains `best.pt` (weights and config),
`tokenizer.json`, `run.json`, `data-meta.json`, `metrics.jsonl` (training and
validation curves), `environment.txt` and `source/` (the exact Python code used for
training). `tests/` contains the student tests. `manifest.json` lists the SHA-256 of
every file.

## Usage

These are custom PyTorch models, not `transformers` models. Run the saved source with
the course environment (PyTorch plus tokenizer dependencies, see `environment.txt`),
from the repository root. Only run code you trust.

```sh
python baseline/source/tools.py generate baseline/best.pt --device cpu --prompt "The" --tokens 50
python variant/source/tools.py  generate variant/best.pt  --device cpu --prompt "The" --tokens 50
python baseline/source/tools.py evaluate baseline/best.pt --text EVAL_TEXT --device cpu
```

## Submitted version

The graded submission is revision `61453587c557d46674cc844d6c6bab886c87c43f`. That
revision contains the course's original package README, and its `manifest.json`
checksums refer to that README. This model card was added in a later commit.
