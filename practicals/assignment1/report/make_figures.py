"""Report figures and tables from the saved per-token losses (no model or GPU needed).

  python assignment1/report/make_figures.py --losses runs/per-token-final/per_token_losses.npz \
      runs/per-token-temps/per_token_losses.npz --data data/a1/final --out assignment1/report/figures

Reads the npz written by per_token_eval.py. All arrays score the same validation tokens
in the same order (loss i belongs to target token val[i + 1]), so differences are paired.
With --data, also writes tables.txt: probability-mixture ensembles and token categories.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from per_token_eval import decile_of                 # also puts assignment1/code on sys.path
from helpers.tokenizer import Tokenizer               # noqa: E402

BASELINE, P2 = "#257de0", "#f47230"                  # same colors as plot-runs / per_token_eval
TEMPERATURE = {"1.1": "#c4c4c4", "1.2": "#9c9c9c", "1.3": "#767676", "1.4": "#545454", "1.5": "#333333"}
SEEDS = [("baseline", "p2"), ("baseline-s26", "p2-s26")]   # (baseline, variant) pairs with the same seed


def decile_means(values, bucket):
    return np.array([values[bucket == d].mean() for d in range(10)])


def cross_seed_buckets(losses):
    """Difficulty decile per token for each seed's comparison, defined by the OTHER seed's baseline.

    Grouping by a compared model's own loss selects tokens where it was unlucky (regression to the
    mean); the other seed's baseline is an independent model of equal quality.
    """
    (base_a, _), (base_b, _) = SEEDS
    return [decile_of(losses[base_b]), decile_of(losses[base_a])]


def plot_decile_differences(ax, losses):
    """p2 − baseline per difficulty decile: mean of the two seeds (line), each seed (markers)."""
    deciles = np.arange(10)
    buckets = cross_seed_buckets(losses)
    per_seed = [decile_means(losses[v] - losses[b], bucket)               # paired within a seed
                for (b, v), bucket in zip(SEEDS, buckets)]
    ax.axhline(0, color="#9c9c9c", linewidth=1)
    for t, color in TEMPERATURE.items():               # baseline at a higher temperature, seed 0
        name = f"base-T{t}"
        if name in losses:
            diff = decile_means(losses[name] - losses["baseline"], buckets[0])
            ax.plot(deciles, diff, color=color, linewidth=1.5, label=f"baseline, T = {t}")
    ax.plot(deciles, np.mean(per_seed, axis=0), color=P2, linewidth=2, label="p = 2 (mean of 2 seeds)")
    for diff, marker in zip(per_seed, ["o", "s"]):
        ax.plot(deciles, diff, linestyle="none", marker=marker, markersize=5,
                markerfacecolor="white", markeredgecolor=P2)
    ax.set_xticks(deciles)
    ax.set_xlabel("token difficulty decile by other-seed baseline loss (0 = easiest)")
    ax.set_ylabel("loss − baseline loss (nats)")
    ax.set_title("Where p = 2 gains and loses, vs. baseline", fontsize=10, loc="left")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left")


def plot_vs_temperature(ax, losses, t="1.3"):
    """p2 − baseline at temperature t, per decile: similar mean loss, different shape?

    Seed 0 only (the temperatures were scored for seed 0); deciles by baseline-s26, which is
    independent of both. T = 1.3 has a slightly higher mean loss than p2 (3.384 vs. 3.362), so it
    is, if anything, favoured on hard tokens: where p2 still wins, the win is not just flattening.
    """
    deciles = np.arange(10)
    diff = decile_means(losses["p2"] - losses[f"base-T{t}"], cross_seed_buckets(losses)[0])
    ax.axhline(0, color=TEMPERATURE[t], linewidth=1.5, label=f"baseline, T = {t}")
    ax.plot(deciles, diff, color=P2, linewidth=2, marker="o", markersize=5,
            markerfacecolor="white", label="p = 2 (seed 0)")
    ax.set_xticks(deciles)
    ax.set_xlabel("token difficulty decile by other-seed baseline loss (0 = easiest)")
    ax.set_ylabel(f"loss − loss at T = {t} (nats)")
    ax.set_title(f"p = 2 vs. a flatter baseline (T = {t}, similar mean loss)", fontsize=10, loc="left")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left")


def temperature_table(losses):
    """Per model: mean loss (M1), p2's objective (M2), p99, cross-seed top decile and easy half."""
    bucket = cross_seed_buckets(losses)[0]
    names = ["baseline"] + [f"base-T{t}" for t in TEMPERATURE if f"base-T{t}" in losses] + ["p2"]
    lines = ["Temperature control, seed 0 (deciles by baseline-s26; T > 1 flattens the trained baseline)",
             f"{'model':12s} {'M1':>6s} {'M2':>6s} {'p99':>6s} {'top decile':>11s} {'deciles 0-4':>12s}"]
    for name in names:
        x = losses[name]
        lines.append(f"{name:12s} {x.mean():6.3f} {np.sqrt(np.mean(x ** 2)):6.3f} {np.percentile(x, 99):6.3f} "
                     f"{x[bucket == 9].mean():11.3f} {x[bucket < 5].mean():12.3f}")
    return lines


GROUPS = [("all", range(10)), ("0-5", range(6)), ("6-8", range(6, 9)), ("9", [9])]


def category_group_table(losses, categories):
    """Per token category and difficulty group: p2 − baseline (both seeds) and p2 − T1.3 (seed 0)."""
    buckets = cross_seed_buckets(losses)
    in_group = lambda bucket, ds: np.isin(bucket, list(ds))
    vs_base = [losses[v] - losses[b] for b, v in SEEDS]
    vs_temp = losses["p2"] - losses["base-T1.3"]
    header = f"{'':22s}" + "".join(f"{g:>8s}" for g, _ in GROUPS) + "  |" + "".join(f"{g:>8s}" for g, _ in GROUPS)
    lines = ["p2 − baseline (mean of seeds) | p2 − baseline at T = 1.3 (seed 0), nats; groups = cross-seed deciles",
             header]
    for name, mask in [("all tokens", np.ones(len(vs_temp), bool))] + categories:
        left = [np.mean([d[mask & in_group(k, ds)].mean() for d, k in zip(vs_base, buckets)]) for _, ds in GROUPS]
        right = [vs_temp[mask & in_group(buckets[0], ds)].mean() for _, ds in GROUPS]
        lines.append(f"{name:22s}" + "".join(f"{x:+8.3f}" for x in left) + "  |"
                     + "".join(f"{x:+8.3f}" for x in right))
    share = lambda mask, ds: 100 * mask[in_group(buckets[0], ds)].mean()
    lines += ["", "Share (%) of each group (cross-seed deciles, seed 0 comparison)", header.split("  |")[0]]
    for name, mask in categories:
        lines.append(f"{name:22s}" + "".join(f"{share(mask, ds):8.1f}" for _, ds in GROUPS))
    return lines


def mixture_loss(loss_a, loss_b, w):
    """Loss of the ensemble (1 - w) * p_a + w * p_b; only the target-token probabilities are needed."""
    return -np.log((1 - w) * np.exp(-loss_a) + w * np.exp(-loss_b))


def ensemble_table(losses, n_bytes):
    bpb = lambda loss: loss.sum() / math.log(2) / n_bytes
    tail = lambda loss: (f"p99 {np.percentile(loss, 99):6.3f}  share p<0.01 {np.mean(loss > math.log(100)):.4f}"
                         f"  M2 {np.sqrt(np.mean(loss ** 2)):.3f}")
    pairs = [("baseline", "baseline-s26"), ("baseline", "p2-s26"), ("baseline-s26", "p2"),
             ("baseline", "p2"), ("p2", "p2-s26")]
    lines = ["Ensembles: (1 - w) * first + w * second, mixing probabilities (val bpb; w = 0 is the first alone)",
             f"{'pair':26s} {'w=0.5':>7s} {'best w':>7s} {'bpb':>7s}"]
    for a, b in pairs:
        best = min(np.linspace(0, 1, 101), key=lambda w: bpb(mixture_loss(losses[a], losses[b], w)))
        lines.append(f"{a + ' + ' + b:26s} {bpb(mixture_loss(losses[a], losses[b], 0.5)):7.4f} "
                     f"{best:7.2f} {bpb(mixture_loss(losses[a], losses[b], best)):7.4f}")
    lines += ["", "Tail at w = 0.5 (all tokens, no grouping)"]
    for name, loss in [("baseline", losses["baseline"]), ("p2", losses["p2"]),
                       ("baseline + baseline-s26", mixture_loss(losses["baseline"], losses["baseline-s26"], 0.5)),
                       ("baseline + p2-s26", mixture_loss(losses["baseline"], losses["p2-s26"], 0.5))]:
        lines.append(f"{name:26s} {tail(loss)}")
    return lines


def token_table(losses, val, tokenizer):
    """What hard tokens are, per difficulty decile (by baseline-s26, as in the seed-0 comparison)."""
    targets, previous = val[1:], val[:-1]
    eot = 0
    text = [tokenizer.token_bytes(i).decode("utf-8", "replace") if i != eot else ""
            for i in range(tokenizer.get_vocab_size())]
    ends_in_space = np.array([t[-1:].isspace() or i == eot for i, t in enumerate(text)])
    capitalized = np.array([t.strip()[:1].isupper() for t in text])
    punctuation = np.array([t.strip() != "" and not any(c.isalnum() for c in t) for t in text])
    counts = np.bincount(targets, minlength=len(text))
    onset = ends_in_space[previous] & (targets != eot)                 # first piece of a new word
    categories = [
        ("word onset", onset),
        ("continuation", ~onset & (targets != eot) & ~punctuation[targets]),
        ("capitalized", capitalized[targets]),
        ("punctuation", punctuation[targets]),
        ("first 16 of window", np.arange(len(targets)) % 512 < 16),     # little context (eval windows)
    ]
    bucket = decile_of(losses["baseline-s26"])
    lines = ["Share (%) of tokens per difficulty decile (by baseline-s26 loss; 0 = easiest)",
             f"{'':22s}" + "".join(f"{d:>7d}" for d in range(10)) + "    all"]
    for name, mask in categories:
        lines.append(f"{name:22s}" + "".join(f"{100 * mask[bucket == d].mean():7.1f}" for d in range(10))
                     + f"{100 * mask.mean():7.1f}")
    frequency = np.log10(counts[targets])
    lines.append(f"{'log10 token count':22s}" + "".join(f"{frequency[bucket == d].mean():7.2f}" for d in range(10))
                 + f"{frequency.mean():7.2f}")

    # Compare categories WITHIN each decile: pooled numbers mix token type with difficulty
    # (continuations are mostly easy, and p2 loses on easy tokens whatever their type).
    buckets = cross_seed_buckets(losses)
    diffs = [losses[v] - losses[b] for b, v in SEEDS]
    cell = lambda mask, d: np.mean([diff[mask & (k == d)].mean() for diff, k in zip(diffs, buckets)])
    pooled = lambda mask: np.mean([diff[mask].mean() for diff in diffs])
    lines += ["", "p2 - baseline (nats) per category and cross-seed decile, mean of both seeds",
              f"{'':22s}" + "".join(f"{d:>7d}" for d in range(10)) + "   pooled"]
    for name, mask in [("all tokens", np.ones(len(targets), bool))] + categories:
        lines.append(f"{name:22s}" + "".join(f"{cell(mask, d):+7.2f}" for d in range(10))
                     + f"  {pooled(mask):+7.3f}")
    if "base-T1.3" in losses:
        lines += [""] + category_group_table(losses, categories)
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--losses", type=Path, nargs="+", required=True, help="one or more per_token_losses.npz")
    parser.add_argument("--data", type=Path, help="prepared data dir (val.bin, tokenizer.json) for the tables")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    losses = {}
    for path in args.losses:                            # later files add rows (e.g. more temperatures)
        with np.load(path) as data:
            losses.update({k: data[k] for k in data.files if not k.endswith(("_entropy", "_top1"))})
    both = "base-T1.3" in losses                       # second panel needs the extra temperatures
    fig, axes = plt.subplots(1, 2 if both else 1, figsize=(12, 3.8) if both else (6.4, 3.6), dpi=200,
                             squeeze=False)
    plot_decile_differences(axes[0, 0], losses)
    if both:
        plot_vs_temperature(axes[0, 1], losses)
    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "deciles.png")
    print(f"saved {args.out / 'deciles.png'}")

    if args.data:
        meta = json.loads((args.data / "meta.json").read_text())
        val = np.fromfile(args.data / "val.bin", dtype=meta["dtype"]).astype(np.int64)
        assert len(val) == len(losses["baseline"]) + 1, "losses must cover every target in val.bin"
        tokenizer = Tokenizer.from_file(args.data / "tokenizer.json")
        lengths = np.array([len(tokenizer.token_bytes(i)) if i != 0 else 0      # end token: no text bytes
                            for i in range(tokenizer.get_vocab_size())])
        n_bytes = lengths[val[1:]].sum()
        lines = ensemble_table(losses, n_bytes) + [""] + token_table(losses, val, tokenizer)
        if both:
            lines += [""] + temperature_table(losses)
        (args.out / "tables.txt").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        print(f"saved {args.out / 'tables.txt'}")


if __name__ == "__main__":
    main()
