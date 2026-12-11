# Decisions and assumptions

One entry per choice: what, why, and any number used. Status: **decided** or **open**.
Much of this goes straight into the report.

## Repo and workflow

- **Keep the fork with the full course layout** (decided). The course commands and sbatch
  scripts assume paths relative to `practicals/`. Also makes it easy to pull upstream fixes
  and Assignment 2.
- **Open `practicals/` as the VS Code workspace** (decided). All commands run from here.
- **Agent use by difficulty** (decided): I write the easy parts, draft the medium ones,
  and do the hard ones step by step with Claude. Rules in `../CLAUDE.md`.

## Data

- **Validation fraction `0.0125`** (decided). Result (`data/a1/splits/split.json`):
  541,041 input documents, 0 duplicates removed, train 534,127 docs (1.59 GB),
  validation 6,914 docs (21.2 MB) = 1.28% of documents, disjoint. Laptop subsets:
  710 train docs (2 MiB cap), 26 val docs (64 KiB cap). Reason for this
  exact value: about 0.5%–2% is a sensible range (below it the estimate gets noisier,
  above it evaluation costs more time and training data); 1.25% is the midpoint.
  Why so much smaller than the usual 80/20 or 90/10: those come from small datasets.
  What matters is the absolute size of the validation set, and here 1% is already
  thousands of documents and millions of scored tokens.
  Supporting arguments:
  - Both models are scored on the same documents, so per-document difficulty cancels out
    in the comparison; a few thousand documents give a stable difference.
  - The full validation set is scored ~31 times per run. Rough estimate: ~10% extra time
    at 1.25% (vs. ~8% at 1%, ~40% at 5%).
  - The training budget (500M tokens) already repeats some training data; a larger
    validation share would increase that repetition.
  - Grading uses a separate held-out set, so validation only selects `best.pt` and
    compares the two runs; it doesn't have to be the final test.
- **Split seed `666`** (decided): chosen once before seeing any split, not tuned.
  Only decides which documents go to validation. The training seed (`seed: 0` in the
  configs) is separate and stays the same for both runs.
- **Validation stays FineWeb** (decided). It selects `best.pt`; choosing checkpoints on
  test-like data would blur validation and test.
- **Optional extra evaluation** (open): the grading set is reportedly not FineWeb. After
  training, score both `best.pt` on a few MB of non-FineWeb text (e.g. Wikipedia,
  Gutenberg) with `tools.py evaluate CHECKPOINT --text FILE` to see whether the
  modification's effect holds under a distribution shift.
- **Split command**: `sbatch assignment1/prepare.sbatch data/raw/training-data.txt data/a1 0.0125 666`
  (job 10633, cluster copy of the script with the GSC account/partition lines removed).

- **Data preparation on local disk** (decided, workaround): on the cluster's NFS `/home`
  the data tools finish their work but crash while deleting their temp folder
  (`OSError: Directory not empty`, NFS keeps deleted-but-open files as `.nfs*`). The split
  (job 10633) completed before the crash. Tokenizer and encoding were run in an interactive
  job with output on the compute node's `/mnt/local`, then copied to `data/a1/`.
  Same commands as `prepare.sbatch`, same results; only the location differs.
- **Final data encoding** (done, 10 Dec): on the cluster login node (compute node fully
  allocated; laptop download too slow), with `nice -n 19`, 2 threads, output to local
  ext4 `/tmp` (avoids the NFS cleanup crash), then copied to `data/a1/final`. sha256:
  tokenizer `09a5f524…` (same as all laptop runs), train.bin `d34128d1…`, val.bin
  `aa3f9c20…`, all matching `meta.json`. Source = the tokenizer's training text
  (`3c736b49…`), 0 duplicates removed.

  | | documents | tokens | bytes | bytes/token |
  |---|---|---|---|---|
  | train | 534,127 | 455,031,835 | 1,589,430,476 | 3.49 |
  | val | 6,914 | 6,059,490 | 21,187,634 | 3.50 |

  Training budget 500,006,912 tokens = ~1.1 passes over the distinct training tokens
  (random windows, so some text is seen twice). Equal bytes/token on train and val:
  the tokenizer compresses both splits alike.
- **Tokenizer**: 4,096 tokens, trained on the train split (helper samples up to 32 MiB).
  `tokenizer.json` is 141 KB.

## Training setup

- **Cluster and GPU** (decided, 10 Dec): the institute cluster's `nvidiaA40` partition,
  one A40 (48 GB) per run, baseline and variant in parallel on node kcs-cc-202
  (jobs 10710, 10711). The course default (RTX 2080 Ti on GSC, 6 h limit) was not needed.
  Submitted with `a40.sbatch`, a local copy of `train.sbatch` (cluster only, not committed):
  partition `nvidiaA40`, `--gres=gpu:A40:1`, no account/nodelist, 12 h limit; rest unchanged.
- **Precision** (decided): float32, as in the course default. bfloat16 would be about 2×
  faster but isn't needed at ~4 h per run. Passed explicitly because the trainer defaults
  to bfloat16 on capable GPUs.
- **Timing test** (`runs/a1-timing`, 300 steps): about 0.39 s/step training + ~48 s per
  evaluation → full run ≈ 30,518 × 0.39 s + 31 evals ≈ 3.7 h (worst case ~5 h).
  Sanity: 27,795,968 params; val 8.42 → 6.03 after 300 steps; LR ended at 10% of peak.
- **Second seed for both conditions** (decided 10 Dec, before any final result): two A40s
  were free, so `runs/a1-baseline-s26` (job 10712) and `runs/a1-variant-s26` (p = 2, job
  10713) run with `--seed 26`. This replaces the earlier plan "p = 0.5 if a GPU is spare":
  2 seeds × 2 conditions replicate the main result and give a baseline-vs-baseline noise
  scale to compare the p = 2 gap against. p = 0.5 was within noise of the baseline on the
  laptop, so a single final run of it would add little. Hand-in models stay seed 0.
- **Effect threshold** (decided 10 Dec, before final results): call a final val_bpb gap
  between conditions an effect only if it is clearly larger than the gap between the two
  baseline seeds (a rough check with 2 seeds, not a significance test; per-token paired
  differences add evidence). Step 1000 for reference: baseline s0 1.8158, s26 1.8217
  (seed gap 0.006), p = 2 s0 1.8723 (+0.057). Early gaps may shrink as the LR decays.
- **Final results** (11 Dec; all 4 runs reached step 30518 / 500,006,912 tokens, ~3.58 h each):

  | val_bpb (val_loss) | seed 0 | seed 26 | seed gap |
  |---|---|---|---|
  | baseline | 1.3404 (3.2487) | 1.3417 (3.2517) | 0.0012 |
  | p = 2 | 1.3872 (3.3620) | 1.3897 (3.3681) | 0.0025 |
  | p = 2 − baseline | +0.0468 | +0.0480 | |

  p = 2 costs ≈ 0.047 bpb (≈ 3.5%), 20–40× the seed gap: an effect by the threshold above,
  in the predicted direction. The gap did not shrink late as guessed: 0.057 (step 1000),
  0.040 (6000), 0.046 (22000), 0.047 (end). Hypothesis to check per token: losses spread
  out as the model improves (variant train M₂ − val M₁: 0.53 → 0.63), so the L-proportional
  weights get more uneven late in training. Hand-in models: seed 0.
- **Same GPU type and precision for both runs** (decided). Otherwise hardware or rounding
  differences mix into the ablation result.

## Assumptions

- Results on different GPUs agree statistically, not bit-for-bit (different kernels,
  non-deterministic atomics in backward). Differences grow over 30k steps.
- A small modification (e.g. SiLU → GELU) may change bits per byte by less than
  seed-to-seed noise. Check with a second laptop-config seed if the gap is small.

- **Laptop sanity threshold** (decided): a working model must beat a unigram baseline
  (token frequencies from laptop train, no context) = **7.50 nats** on laptop val.
  Uniform guessing = ln(4096) = 8.32. `runs/laptop-baseline` (9 Dec): val 8.34 → 6.73
  after 500 updates, so it uses context. My earlier guess of 5–6 was too optimistic.

## Modification

- **Choice** (decided, 10 Dec, before the GPU run): aggregate per-token training losses with a
  **power mean M_p, p = 2** instead of the plain mean (p = 1). `Config.loss_power`, set with
  `train.py --loss-power 2.0`; default 1.0 = baseline, bit-identical to the old loss.
  Validation/bpb is unaffected: the supplied evaluator computes its own plain mean CE.
- **Framing**: mean CE = −log(geometric mean of correct-token probabilities), so the baseline
  maximizes Nash welfare over token positions. For losses (bads) p > 1 is inequality-averse:
  p = 2 sits between Nash (p = 1) and Rawls/minimax (p → ∞). Gradient weight per token ∝ L_i^(p−1),
  i.e. ∝ L_i for p = 2: hard tokens get more of the learning signal.
- **Expected effect** (written before training): slightly **worse** best validation bpb than the
  baseline, because bpb is exactly the plain mean the baseline optimizes. In exchange, lower loss
  on the hardest tokens (M_2, upper percentiles of per-token loss). Possibly relatively better
  under distribution shift (robust-optimization argument), but that is speculative.
- **Parameters and compute**: no change in parameter count (~28M); extra compute negligible
  (a power and a mean over B·T per-token losses per step).
- **Laptop evidence** (laptop config, val bpb at step 500):

  | | seed 0 | seed 1 |
  |---|---|---|
  | baseline p=1 | 2.7356 | 2.7327 |
  | p=0.5 | 2.7318 | 2.7308 |
  | p=2 | 2.7411 | 2.7833 |

  Seed-to-seed noise of the baseline ≈ 0.003 bpb. p=0.5 is within noise of the baseline;
  p=2 is worse on both seeds (+0.006, +0.051), learns more slowly from step 200 on, and is
  stable (max grad norm 1.73 vs. 1.67). Laptop runtimes (45–106 s) varied with machine load,
  not with the loss.
- **Why p = 2 rather than 0.5**: clearer hypothesis and a measurable effect; p = 0.5 showed
  no difference beyond noise. Alternatives considered and not chosen: untied embeddings,
  GELU, Muon optimizer (not a model feature, needs helper changes, untuned learning rate).
- **Analysis plan**: score both final models' per-token validation losses with several
  aggregators (M_0.5, M_1, M_2, 99th percentile, share of tokens with p < 0.01) to test
  whether p = 2 trades average performance for the tail. Script:
  `report/per_token_eval.py` (bpb matches the supplied evaluator exactly).
  - **Temperature control**: also score the baseline with logits / T, T ∈ {1.1, 1.2}
    (`--run base_T1.2=RUN@1.2`). Question: does p = 2 beat the baseline at its best
    temperature on the tail? On the laptop (seed 1) it did not: baseline at T = 1.2 was
    better than p = 2 in every decile (bpb 2.7557 vs. 2.7833, p99 9.74 vs. 9.94), so the
    laptop-scale effect of p = 2 looks like hedging plus slower learning. T = 1 is the
    optimum for the mean (T = 0.9: 2.7347, T = 1.1: 2.7412), and T = 1.1 costs +0.009 bpb
    but lowers p99 by 0.31: near the optimum the mean is flat, the tail is not.
  - Also evaluate `last.pt`, not only `best.pt`.
  - A p = 0.5 GPU run only if a spare GPU is available; it must not delay the two
    required runs.

## Test thresholds

- **Overfit test** (`test_overfits_one_batch`, decided): 1 layer, width 16, 2 heads,
  context 8, vocab 32, two fixed sequences of 9 IDs, 100 AdamW updates at `lr=1e-2`.
  Measured (seeds 0, 1, 666): first loss 3.48–3.50, last 0.006–0.008. At `lr=1e-3` the
  last loss is only ~1.78, too slow for a clear check, hence `1e-2`.
  Asserts: first loss within 0.3 of `ln(32) = 3.47` (untrained model guesses uniformly;
  catches wrong init/logit scale) and last loss `< 0.1` (~15x margin over measured,
  so not flaky, but far below the start).
