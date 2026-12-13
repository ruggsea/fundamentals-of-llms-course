# Assignment 1: a small GPT, and training it with a power-mean loss

This folder contains a ~28M-parameter GPT implemented and pre-trained on 500M tokens, plus a variant
trained with a different loss. Everything except the loss is identical: data, tokenizer,
architecture, seed and training budget.

- **Baseline:** mean per-token cross-entropy (p = 1).
- **Variant:** power mean of per-token losses with p = 2, `sqrt(mean(L²))`. Each token's
  gradient weight then grows with its loss, so the hardest tokens get more attention.

## Models on Hugging Face

**https://huggingface.co/andiiiii/llm-assignment1-gpt28m**, revision
**`61453587c557d46674cc844d6c6bab886c87c43f`**. Both models are in one repository, under
`baseline/` and `variant/`. The upload receipt is
[`../submissions/a1-receipt.json`](../submissions/a1-receipt.json).

## Results

Validation set: 6,914 held-out documents, 6,059,490 tokens. Bits per byte (bpb) at the final step (30,518), lower is better:

| Run | Seed 0 (submitted) | Seed 26 |
|---|---|---|
| Baseline (p = 1) | **1.3404** | 1.3417 |
| Variant (p = 2) | 1.3872 | 1.3897 |

The variant is worse by 0.047 bpb, 20–40× the difference between seeds. It is better on
the hardest 10% of tokens and on its own objective. The report has the analysis.

| | |
|---|---|
| Parameters | 27,795,968 (8 layers, 8 heads, width 512, context 512, tied embeddings) |
| Vocabulary | 4,096 (supplied BPE, trained on the training split) |
| Training tokens | 500,006,912 (30,518 steps × 32 × 512) |
| Hardware / runtime | one NVIDIA A40, float32, ≈3.6 h per run |

## Where things are

| What | Where |
|---|---|
| Report | [`report/report.md`](report/report.md) (PDF: TODO) |
| Model and training code | [`code/model.py`](code/model.py), [`code/train.py`](code/train.py) |
| Tests | [`tests/test_student.py`](tests/test_student.py) (3 tests, each with what it catches and misses); supplied tests in `tests/` |
| Test explanations and bug demo | *(TODO: `report/tests.md`, `report/bug_demo/`)* |
| Decisions and numbers | [`DECISIONS.md`](DECISIONS.md) (every choice, with date and reason) |
| Figures and analysis scripts | [`report/figures/`](report/figures/), [`report/per_token_eval.py`](report/per_token_eval.py), [`report/make_figures.py`](report/make_figures.py) |
| Configs | [`configs/final.json`](configs/final.json) (GPU runs), [`configs/laptop.json`](configs/laptop.json) (local checks) |

## How to run

All commands run from `practicals/`. See [`../setup.md`](../setup.md) for the environment.

```sh
source .venv/bin/activate
uv pip install -r assignment1/code/requirements.txt
python -m pytest assignment1/tests -q          # 7 tests: 4 supplied + 3 own
```

### 1. Data and tokenizer

```sh
hf download idealab-cs2/fundamentals-of-llms-training-data training-data.txt source.json \
  --repo-type dataset --revision 9624da983649aa6c90f4dbb260b2b9c87de5350c --local-dir data/raw

python assignment1/code/tools.py split-data --input data/raw/training-data.txt \
  --out data/a1/splits --val-fraction 0.0125 --seed 666
python assignment1/code/tools.py train-tokenizer --input data/a1/splits/train.txt \
  --out data/a1/tokenizer --vocab-size 4096
python assignment1/code/tools.py prepare \
  --input data/a1/splits/train.txt --val-input data/a1/splits/val.txt \
  --out data/a1/final --tokenizer data/a1/tokenizer/tokenizer.json
```

The split has 534,127 training and 6,914 validation documents, assigned by hash, with none in common
(`data/a1/splits/split.json`).

### 2. Quick check on a laptop

Encode the laptop subsets the same way (`prepare` with `laptop-train.txt` / `laptop-val.txt`,
output `data/a1/laptop`), then:

```sh
python assignment1/code/train.py --config assignment1/configs/laptop.json \
  --data data/a1/laptop --out runs/laptop-baseline --device cpu
```

### 3. Final runs (GPU, Slurm)

```sh
sbatch assignment1/train.sbatch data/a1/final runs/a1-baseline
sbatch assignment1/train.sbatch data/a1/final runs/a1-variant --loss-power 2.0
# second seed, used only to measure the noise between runs
sbatch assignment1/train.sbatch data/a1/final runs/a1-baseline-s26 --seed 26
sbatch assignment1/train.sbatch data/a1/final runs/a1-variant-s26 --loss-power 2.0 --seed 26
```

The runs were submitted with a local copy of `train.sbatch` that differs only in its Slurm
header: partition `nvidiaA40`, `--gres=gpu:A40:1`, 12 h limit, and no account/nodelist
lines. Training arguments were unchanged (`final.json`, float32). Each run needs a new
output folder. A completed run ends with `step: 30518, tokens: 500006912` in `metrics.jsonl`.

### 4. Evaluation and figures

```sh
python assignment1/code/tools.py plot-runs runs/a1-baseline runs/a1-variant \
  --out assignment1/report/figures/comparison.png

python assignment1/report/per_token_eval.py --data data/a1/final --device cuda \
  --out runs/per-token-final \
  --run baseline=runs/a1-baseline --run p2=runs/a1-variant \
  --run baseline-s26=runs/a1-baseline-s26 --run p2-s26=runs/a1-variant-s26 \
  --run base-T1.1=runs/a1-baseline@1.1 --run base-T1.2=runs/a1-baseline@1.2

# more temperatures (a later, separate job; baseline and p2 again, giving identical losses)
python assignment1/report/per_token_eval.py --data data/a1/final --device cuda \
  --out runs/per-token-temps \
  --run baseline=runs/a1-baseline --run p2=runs/a1-variant \
  --run base-T1.3=runs/a1-baseline@1.3 --run base-T1.4=runs/a1-baseline@1.4 \
  --run base-T1.5=runs/a1-baseline@1.5

# CPU only, no checkpoints needed: reads the saved per-token losses
python assignment1/report/make_figures.py \
  --losses runs/per-token-final/per_token_losses.npz runs/per-token-temps/per_token_losses.npz \
  --data data/a1/final --out assignment1/report/figures
```

- `per_token_eval.py` (needs the checkpoints; run on the GPU) scores every validation token
  with each checkpoint. It saves the per-token losses (`per_token_losses.npz`), plus
  bpb, M_p, percentiles and decile tables, in `output.txt`.
- `RUN@T` scores a checkpoint at softmax temperature T. That's the control for the
  variant's lower confidence.
- `make_figures.py` writes `figures/deciles.png` and `figures/tables.txt` (ensembles,
  token categories, temperature control). Deciles are cross-seed: tokens are grouped by
  the loss of the baseline with the other seed.

### 5. Package, upload and verify the models

```sh
python assignment1/code/tools.py submission package \
  --baseline runs/a1-baseline --variant runs/a1-variant \
  --tests assignment1/tests/test_student.py --out submissions/a1
python assignment1/code/tools.py submission upload submissions/a1 \
  --repo-id andiiiii/llm-assignment1-gpt28m --receipt submissions/a1-receipt.json
python assignment1/code/tools.py submission check \
  --receipt submissions/a1-receipt.json --out submissions/a1-downloaded --trust-code
```

## Use of AI tools and sources

This assignment was created with the assistance of Anthropic's Claude Opus 5.5
