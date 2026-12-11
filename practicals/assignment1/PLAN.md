# Assignment 1 plan

Deadline **Sun 13 Dec 2026, 23:59**. Interview 16–18 Dec. Tick items as they're done.

## Schedule
- **Wed 9**: laptop data, `make_targets`, `Block.forward`, `Attention.forward`; start final-data encoding on cluster
- **Thu 10**: `GPT.forward`, `train_step`, tests, overfit check, laptop run, GPU timing test, **start baseline** (6 h job limit, no resume)
- **Fri 11**: choose + implement modification, **start variant**; write 3 tests + bug demo while GPUs run
- **Sat 12**: plots, package, upload, verify, report, README
- **Sun 13**: buffer; email by 23:59
- **Mon 14–Tue 15**: interview prep

## 0. Setup
- [x] Add `upstream` remote, create branch `assignment1`
- [x] Create `.venv`, install requirements
- [x] Download raw data to `data/raw/` (~1.5 GiB) (on cluster only)

## 1. Data and tokenizer
- [x] Split documents (`split-data`), check counts in `split.json`, check no overlap
- [x] Train tokenizer (vocab 4096), try `tokenize` on a sentence
- [x] Encode laptop data → `data/a1/laptop` (9 Dec, tokenizer sha256 09a5f524…)

## 2. Implement the TODOs (one at a time)
- [x] `make_targets` (easy, I write)
- [x] `Block.forward` (easy, I write) — checked vs. hand computation with stubbed attention; full test pending
- [x] `Attention.forward` (hard, step by step together) — shape + causality check passes; full test with GPT.forward
- [x] `GPT.forward` (medium, I draft) — forward test passes; validation + ignore_index checked
- [x] `train_step` (medium, I draft)
- [x] Supplied tests pass (4 passed, 9 Dec)
- [x] Overfit check: 1 layer, width 16, 2 heads, context 8, one fixed batch, 100 updates → loss clearly drops (3.48 → 0.006, now student test #1)

## 3. Laptop run
- [x] `laptop.json` run: loss decreases, look at metrics and a generated sample (`runs/laptop-baseline`: val 8.34 → 6.73, bpb 2.74, beats unigram 7.50; 45 s CPU)

## 4. Final baseline
- [x] Decide cluster, GPU and precision: A40 (`nvidiaA40`), float32, 1 GPU per run (DECISIONS.md)
- [x] Encode final data → `data/a1/final` on the cluster (10 Dec, login node, `/tmp` then copied; tokenizer 09a5f524…, train.bin d34128d1…, val.bin aa3f9c20…, all match meta.json)
- [x] Short timing test on the GPU (`runs/a1-timing`: ~0.39 s/step, ≈ 3.7 h per full run)
- [x] Train `runs/a1-baseline` (job 10710, val_bpb 1.3404); last line of `metrics.jsonl`: `step: 30518`, `tokens: 500006912`

## 5. Modification
- [x] Choose it, write down the expected effect *before* training (power-mean loss, p = 2; DECISIONS.md)
- [x] Implement and test it on the laptop config (`--loss-power`; 2 seeds × p ∈ {0.5, 1, 2})
- [x] Train `runs/a1-variant` (job 10711, `--loss-power 2.0`, val_bpb 1.3872) (same GPU type, precision, seed, data)
- [x] Extra seed (jobs 10712/10713; baseline 1.3417, p = 2 1.3897): `runs/a1-baseline-s26`, `runs/a1-variant-s26` (`--seed 26`), for the noise estimate

## 6. Tests, comparison, hand-in
- [ ] Three tests in `test_student.py`, each with: bug it catches, what it misses
- [ ] Bug demo for one test: bug diff, failing output, fix, passing output
- [ ] `plot-runs` comparison plot, best validation bits per byte for both runs
- [ ] Package, upload, verify (`submission.md`); commit `a1-receipt.json`
- [ ] Report (≤ 2 pages): plots, results table, split info, expected vs. actual effect, agent use
- [ ] Root `README.md`: how to run, HF link + full revision ID
- [ ] Email GitHub link; give both instructors access

## 7. Interview prep
- [ ] Script: one update on a tiny CPU batch (inputs, targets, logits, loss, one param's grad and value before and after)
- [ ] Can explain: split, targets, one test + bug, zero_grad, clipping, AdamW, ablation result
