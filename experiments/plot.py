"""
plot.py
=======
SOURCE: Codex support. Plotting conventions follow Stable-Baselines3 / rliable
guidance: show mean with a shaded confidence band across seeds, never a single
run (Agarwal et al., 2021; Henderson et al., 2018).

Reads results/raw/*.csv and writes publication figures to results/figures/:
  fig1_training_curves.png   mean +/- 95% CI training profit vs episode,
                             Standard DQN vs LP-Residual, one panel per regime
  fig2_final_profit.png      grouped bar chart of final eval profit with 95% CI
                             error bars, all methods x all regimes
  fig3_sample_efficiency.png convergence speedup + warm-start comparison

USAGE:
  python experiments/plot.py
"""

import sys, os, csv, json
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REGIMES = ["stable", "seasonal", "increasing", "shock",
           "seasonal_increasing", "seasonal_increasing_shock"]
PRETTY = {"stable": "Stable", "seasonal": "Seasonal", "increasing": "Increasing",
          "shock": "Shock", "seasonal_increasing": "Seasonal+Trend",
          "seasonal_increasing_shock": "Seasonal+Trend+Shock"}
METHOD_ORDER = ["bare-LP", "safety-LP", "base-stock", "standard-DQN", "LP-Residual-DQN"]
COLORS = {"bare-LP": "#9e9e9e", "safety-LP": "#ff9800", "base-stock": "#4caf50",
          "standard-DQN": "#2196f3", "LP-Residual-DQN": "#d32f2f"}


def read_eval(path):
    rows = []
    for r in csv.DictReader(open(path)):
        rows.append((r["method"], r["regime"], float(r["profit"])))
    return rows


def read_curves(path):
    # method -> regime -> list of per-seed arrays
    raw = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in csv.DictReader(open(path)):
        raw[r["method"]][r["regime"]][int(r["train_seed"])].append(
            (int(r["episode"]), float(r["profit"])))
    out = defaultdict(lambda: defaultdict(list))
    for m in raw:
        for rg in raw[m]:
            for sd, pairs in raw[m][rg].items():
                pairs.sort()
                out[m][rg].append(np.array([p for _, p in pairs]))
    return out


def ci95(mat, axis=0):
    """mean and half-width of a normal-approx 95% CI across seeds."""
    mean = mat.mean(axis=axis)
    sem = mat.std(axis=axis, ddof=1) / np.sqrt(mat.shape[axis])
    return mean, 1.96 * sem


def smooth(x, w=20):
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="valid")


def fig1_training_curves(curves, outdir):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for ax, rg in zip(axes.flat, REGIMES):
        for m in ["standard-DQN", "LP-Residual-DQN"]:
            seeds = curves.get(m, {}).get(rg, [])
            if not seeds:
                continue
            L = min(len(s) for s in seeds)
            mat = np.array([smooth(s[:L]) for s in seeds])
            mean, hw = ci95(mat)
            x = np.arange(len(mean))
            label = "LP-Residual (ours)" if m == "LP-Residual-DQN" else "Standard DQN"
            ax.plot(x, mean, color=COLORS[m], label=label, lw=1.8)
            ax.fill_between(x, mean - hw, mean + hw, color=COLORS[m], alpha=0.2)
        ax.set_title(PRETTY[rg], fontsize=11)
        ax.grid(alpha=0.3)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Episode profit")
    axes.flat[0].legend(fontsize=9, loc="lower right")
    fig.suptitle("Training curves: mean \u00b1 95% CI across seeds "
                 "(LP-Residual warm-starts from the LP base)", fontsize=12)
    fig.tight_layout()
    p = os.path.join(outdir, "fig1_training_curves.png")
    fig.savefig(p, dpi=130); plt.close(fig)
    return p


def fig2_final_profit(eval_rows, outdir):
    # aggregate mean + 95% CI per (method, regime)
    agg = defaultdict(list)
    for m, rg, p in eval_rows:
        agg[(m, rg)].append(p)
    fig, ax = plt.subplots(figsize=(14, 6))
    n_m = len(METHOD_ORDER)
    width = 0.15
    x = np.arange(len(REGIMES))
    for i, m in enumerate(METHOD_ORDER):
        means, errs = [], []
        for rg in REGIMES:
            v = np.array(agg.get((m, rg), [np.nan]))
            means.append(np.nanmean(v))
            errs.append(1.96 * np.nanstd(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0)
        label = "LP-Residual (ours)" if m == "LP-Residual-DQN" else m
        ax.bar(x + (i - n_m / 2) * width + width / 2, means, width,
               yerr=errs, capsize=2, label=label, color=COLORS[m],
               edgecolor="black", linewidth=0.4)
    ax.set_xticks(x); ax.set_xticklabels([PRETTY[r] for r in REGIMES], rotation=15, ha="right")
    ax.set_ylabel("Mean episode profit (95% CI)")
    ax.set_title("Final policy profit by method and regime "
                 "(baselines tuned per regime; learned methods one fixed config)")
    ax.legend(fontsize=9, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(2000, None)
    fig.tight_layout()
    p = os.path.join(outdir, "fig2_final_profit.png")
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    return p


def fig3_sample_efficiency(curves, outdir):
    # convergence speedup + warm start per regime
    speedups, sd_warm, rs_warm, labels = [], [], [], []
    for rg in REGIMES:
        sd = curves.get("standard-DQN", {}).get(rg, [])
        rs = curves.get("LP-Residual-DQN", {}).get(rg, [])
        if not sd or not rs:
            continue
        sd_final = np.mean([np.mean(c[-50:]) for c in sd])
        rs_final = np.mean([np.mean(c[-50:]) for c in rs])
        thr = 0.9 * max(sd_final, rs_final)

        def conv(c):
            sm = np.convolve(c, np.ones(20) / 20, mode="valid")
            h = np.where(sm >= thr)[0]
            return (int(h[0]) + 20) if len(h) else len(c)
        sc = np.mean([conv(c) for c in sd]) / max(np.mean([conv(c) for c in rs]), 1e-9)
        speedups.append(sc)
        sd_warm.append(np.mean([np.mean(c[:20]) for c in sd]))
        rs_warm.append(np.mean([np.mean(c[:20]) for c in rs]))
        labels.append(PRETTY[rg])

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
    y = np.arange(len(labels))
    a1.barh(y, speedups, color="#d32f2f", edgecolor="black", linewidth=0.4)
    a1.set_yticks(y); a1.set_yticklabels(labels)
    a1.axvline(1.0, color="k", ls="--", lw=1, label="parity (1x)")
    a1.set_xlabel("Convergence speedup (x faster than Standard DQN)")
    a1.set_title("Sample efficiency (higher = faster)")
    for i, v in enumerate(speedups):
        a1.text(v + 0.05, i, f"{v:.1f}x", va="center", fontsize=9)
    a1.legend(); a1.grid(axis="x", alpha=0.3)

    w = 0.38
    a2.barh(y - w / 2, sd_warm, w, color="#2196f3", label="Standard DQN", edgecolor="black", linewidth=0.4)
    a2.barh(y + w / 2, rs_warm, w, color="#d32f2f", label="LP-Residual (ours)", edgecolor="black", linewidth=0.4)
    a2.set_yticks(y); a2.set_yticklabels(labels)
    a2.set_xlabel("Profit in first 20 episodes")
    a2.set_title("Warm start (LP base gives a high starting point)")
    a2.legend(); a2.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    p = os.path.join(outdir, "fig3_sample_efficiency.png")
    fig.savefig(p, dpi=130); plt.close(fig)
    return p


def main():
    indir, outdir = "results/raw", "results/figures"
    os.makedirs(outdir, exist_ok=True)
    eval_rows = read_eval(os.path.join(indir, "eval_episodes.csv"))
    curves = read_curves(os.path.join(indir, "train_curves.csv"))
    p1 = fig1_training_curves(curves, outdir)
    p2 = fig2_final_profit(eval_rows, outdir)
    p3 = fig3_sample_efficiency(curves, outdir)
    print("Wrote:")
    for p in (p1, p2, p3):
        print(" ", p)


if __name__ == "__main__":
    main()
