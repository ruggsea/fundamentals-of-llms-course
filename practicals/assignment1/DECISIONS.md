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
- **Difficulty deciles for the report: cross-seed** (decided 11 Dec). Tokens are grouped by
  the loss of the baseline trained with the *other* seed (seed-0 comparison grouped by
  baseline-s26, and vice versa; temperature rows by baseline-s26). Reason: grouping by a
  compared model's own loss selects tokens where it was unlucky (regression to the mean).
  The two baseline seeds correlate 0.95 per token but differ by std 0.80 nats. Decile 9,
  p2 − baseline (mean of seeds): own-baseline grouping −0.80, cross-seed −0.52, mean of
  the 4 trained models −0.53, mean of all 6 eval rows −0.57. `per_token_eval.py` output
  tables use the all-rows mean; `make_figures.py` uses cross-seed.
  Side finding: grouped by token rarity in val, p2's gain is small even for the rarest
  decile (−0.07) and the cost largest for the most common tokens (+0.31): p2 helps tokens
  that are hard *in context*, not rare vocabulary.
- **Ensemble analysis** (11 Dec; `make_figures.py` → `figures/tables.txt`). Mixing
  probabilities, (1 − w)·p_a + w·p_b, needs only each model's target-token probability, so
  it is exact from the per-token losses. Best val bpb: baseline + baseline-s26 1.3118
  (w 0.49); baseline + p2-s26 1.3247 (w 0.28); baseline + p2 (same seed) 1.3264. My guess
  that p2 is the better ensemble partner was wrong on average: a second seed helps more.
  On the tail (w = 0.5) p2 is the better partner: M₂ 4.019 vs 4.078, share p < 0.01
  28.3% vs 28.7%. Same mean-vs-tail trade-off, one level up. p2 alone beats the baseline
  on its own objective on held-out data (M₂ 4.069 vs 4.175). Caveats: w chosen on val
  (one parameter, 6M tokens); ensembles cost 2× inference, so analysis only.
- **What makes tokens hard** (11 Dec; same tables). Mainly word onsets (first piece of a
  new word): 81% of the hardest decile vs 8% of the easiest; baseline loss 4.68 on onsets
  vs 2.09 on continuations. Weaker: capitalized tokens in the harder half, little context
  (first 16 tokens of an eval window: 4.7% vs 1.3%), frequency (decile 9 tokens ~3× rarer).
  **Correction (Simpson's paradox):** pooled, p2 looks worst on continuations (+0.16) and
  punctuation (+0.21) vs word onsets (+0.06). But within *every* decile p2 does better on
  continuations than on onsets (decile 0: +0.34 vs +0.51; decile 9: −0.87 vs −0.44).
  Continuations are mostly easy (87% of decile 0, 18% of decile 9), and p2 loses on easy
  tokens whatever their type. Reweighted to the onsets' difficulty mix: continuations
  −0.26 vs onsets +0.06. So p2's cost falls on easy tokens, not on a token type; report
  the within-decile matrix (`tables.txt`), not pooled category numbers.
  Hypothesis: at equal loss, continuation errors are confident wrong completions and
  onset errors are spread-out guesses; p2's hedge insures the former. **Checked (11 Dec,
  entropy of baseline-s26, cross-seed):** within the same decile the baseline is much
  surer on continuations (decile 9 entropy 3.46 vs 5.16 nats on onsets). In every decile
  p2 does best where the baseline was surest (decile 9: −0.83 sure third, −0.31 unsure
  third). Conditioning on entropy shrinks the continuation − onset gap from −0.29 to
  −0.09, so about two thirds of the category effect is confidence. Summary: p2 pays off
  where the baseline is confidently wrong and costs most where it is right but unsure.
  The baseline is not overconfident on average (T > 1 raises its mean loss), so p2 is
  insurance against confident errors, not a calibration fix.
- **Controls for p2: temperature only** (decided 11 Dec). Also checked post-hoc mixing of the
  baseline with uniform or unigram (laptop-train counts) distributions: dominated (ε = 0.2:
  decile 9 only −0.13 vs −0.47 for T = 1.2 at similar easy-token cost; M₂ worse than the
  baseline), because a fixed floor helps only the extreme tokens while temperature, like
  p2, acts in proportion to the loss. Not in the report, to keep it focused.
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
  `train.py --loss-power 2.0`; default 1.0 = baseline, the same plain mean CE as the old loss.
  Correction (13 Dec): equal to `F.cross_entropy` only up to float rounding, not bit-identical
  (84/200 random cases bit-identical, differences ~2e-7, from summation order); test 3 uses
  `allclose`. Irrelevant for the experiment (last float32 bit).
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

- **Three tests** (decided 12–13 Dec): overfit one batch, causality, loss_power. Checked the
  supplied tests (`test_interfaces.py`, `test_bpe_interfaces.py`): shapes, finite loss, one
  step runs, BPE round trip; none checks that the loss decreases. Their docstring says they
  "do not establish causal masking, target alignment or correct updates": the overfit test
  covers correct updates and (via a 0..8 check) target alignment, the causality test covers masking, and the
  loss_power test covers the modification. So the overfit test goes beyond the supplied
  tests and counts as one of the three. Considered and dropped: a fourth test that the
  nonfinite-gradient guard fires before `optimizer.step()` (inject inf via a gradient
  hook); the guard never fired in the 4 full runs (largest grad norm ~51, early, finite).
- **Overfit test** (`test_overfit_one_batch`, decided): 1 layer, width 16, 2 heads,
  context 8, vocab 32, two fixed sequences of 9 IDs, 100 AdamW updates at `lr=1e-2`.
  Measured (seeds 0, 1, 666): first loss 3.48–3.50, last 0.006–0.008. At `lr=1e-3` the
  last loss is only ~1.78, too slow for a clear check, hence `1e-2`.
  Asserts: first loss within 0.3 of `ln(32) = 3.47` (untrained model guesses uniformly;
  catches wrong init/logit scale) and last loss `< 0.1` (~15x margin over measured,
  so not flaky, but far below the start).
  Verified 13 Dec which bugs the memorizing part catches: missing backward or optimizer
  step fail (last loss stays 3.48). Not caught: a reversed target shift (memorizing the
  previous token is easy: last 0.008), no shift (fails only by luck: first loss 3.16, 0.31
  off ln 32), a missing zero_grad (Adam rescales accumulated gradients: last 0.025). Hence
  the added check `make_targets(0..8)`: targets must equal inputs + 1.

## Future work (ideas, not done)

Follow from the results above; papers listed from memory, verify before citing.

- **Excess-loss weighting.** p2 upweights all hard tokens, including unlearnable ones (IDs,
  random names). Weight by loss minus a reference model's loss instead, so only
  learnable-hard tokens get more weight. Rho-1 (Lin et al., NeurIPS 2024, arXiv
  2404.07965) does this by token selection, building on RHO-LOSS (Mindermann et al., ICML
  2022). The reference must know more than the current model: the other seed is useless
  here (excess loss vs an equal model is mostly seed noise, std 0.8 per token); the final
  baseline used while training a new model from scratch would work. Expectation: Rho-1's
  gains come from a reference trained on better data and show on downstream tasks; on
  in-distribution bpb, skipping tokens likely costs (bpb counts every token), at most a
  faster start (curriculum effect). Also +1 reference forward pass per step.
- **Self-distillation from the trained baseline.** Train a new model on the baseline's
  full predicted distribution (soft targets, KL) instead of, or mixed with, the one-hot
  next token. Soft targets carry *where* to be uncertain and which wrong tokens are almost
  right: learned humility, unlike uniform (label smoothing) or loss-sized (p2) hedging.
  Students distilled from a same-size teacher can beat it ("born-again networks",
  Furlanello et al., ICML 2018). The ensemble result (1.3118 vs 1.3404 bpb) shows two
  runs hold complementary knowledge that distillation could compress into one model.
  Fair comparison: it uses two training runs, so compare against other two-run uses
  (the ensemble, or one run trained twice as long), not the single baseline. Note:
  teachers trained with label smoothing distill worse (Müller et al., NeurIPS 2019).
- **Other "less confident" methods at equal cost.** Compare p2 with label smoothing
  (Müller, Kornblith, Hinton, NeurIPS 2019) and a confidence penalty (Pereyra et al.,
  2017) at matched bpb cost: does p2 put its humility in better places (confident errors)?
- **Learned per-token temperature.** A small head predicting T per position could keep
  the tail gains without the cost on easy tokens (follows from the entropy result).
- **Who are the individuals?** p2 is egalitarian over tokens. Power means or worst-case
  over documents or domains is closer to fairness/robustness: Group DRO (Sagawa et al.,
  ICLR 2020), DoReMi (Xie et al., NeurIPS 2023), welfare/malfare power means across
  groups (Cousins, NeurIPS 2021), Hashimoto et al. (ICML 2018).
- **Tilted ERM** (Li et al., ICLR 2021) instead of power means: exponential tilt, a smooth
  knob from mean to max; negative tilt gives robustness to outliers (noise-hard tokens).
- **p near 1 and p schedules.** Near p = 1 the bpb cost grows ~(p − 1)² while the tail
  change is ~linear in (p − 1). Rough prediction from the p = 2 run for p = 1.2: bpb
  cost ≈ 0.047 · 0.04 ≈ 0.002 (below seed noise), M₂ ≈ 4.15 (baseline 4.175). Write this
  down before any p = 1.2 run. Schedules (p: 2 → 1 during the LR decay) would show how
  much tail gain survives a return to mean cross-entropy.
- **Best p for bpb at a fixed budget.** A quadratic through the laptop means (p = 0.5, 1, 2)
  puts the minimum near p ≈ 0.55 with a 0.003 gain, below laptop seed noise (p = 2 seeds
  differ by 0.042). At the optimum theory favors p = 1, but the full runs are not
  converged (val loss still −0.005 per 1000 steps at the end; ~18 tokens per parameter),
  so a slightly different p could help at fixed compute. No sign of that for p = 2 (gap
  stable from 22k steps). Testing p < 1 properly needs several seeds per p (a sweep).
- **Effects beyond loss.** Distribution shift (Wikipedia eval with contamination check);
  generation quality, where loss truncation (Kang & Hashimoto, ACL 2020) finds that
  dropping high-loss examples helps, the opposite direction of p2.
- **Background.** Focal loss (Lin et al., ICCV 2017); CVaR DRO (Levy et al., NeurIPS
  2020); calibration and temperature scaling (Guo et al., ICML 2017); proper scoring rules
  (Gneiting & Raftery, JASA 2007); hard vs ambiguous examples (Swayamdipta et al., EMNLP
  2020); deep ensembles (Lakshminarayanan et al., NeurIPS 2017).
