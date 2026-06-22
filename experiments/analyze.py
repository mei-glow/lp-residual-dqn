"""
analyze.py
==========
SOURCE: Codex support. Statistical tools follow Agarwal et al. (NeurIPS 2021,
"Deep RL at the Edge of the Statistical Precipice" / rliable): report interval
estimates (bootstrap CIs) and robust aggregates (IQM), not bare point
estimates. Inventory metrics follow Gijsbrechts et al. (2022) and OR-Gym.

Reads results/raw/{eval_episodes.csv, train_curves.csv} and writes
paper-ready tables to results/tables/:

  table1_profit.csv        per (method,regime): mean, std, 95% CI, IQM
  table2_metrics.csv       per (method,regime): fill/stockout/inventory means
  table3_convergence.csv   per (regime): episodes-to-threshold, std-DQN vs ours,
                           plus warm-start (first-20-episode) profit
  table4_summary.csv       win counts, mean rank, prob. of improvement
  table5_significance.csv  bootstrap prob(LP-Residual > each baseline) per regime

USAGE:
  python experiments/analyze.py
  python experiments/analyze.py --indir results/raw --outdir results/tables
"""

import sys, os, csv, argparse, json
from collections import defaultdict
import numpy as np

RNG = np.random.RandomState(0)


# ----------------------------- stats helpers ----------------------------- #
def bootstrap_ci(values, n_boot=10000, alpha=0.05):
    """Percentile bootstrap CI for the MEAN. Returns (lo, hi)."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return (float(values.mean()) if len(values) else float("nan"),) * 2
    means = np.array([RNG.choice(values, len(values), replace=True).mean()
                      for _ in range(n_boot)])
    return float(np.percentile(means, 100 * alpha / 2)), \
           float(np.percentile(means, 100 * (1 - alpha / 2)))


def iqm(values):
    """Interquartile mean: mean of the middle 50% (robust to outliers)."""
    v = np.sort(np.asarray(values, dtype=float))
    if len(v) < 4:
        return float(v.mean()) if len(v) else float("nan")
    lo, hi = int(0.25 * len(v)), int(0.75 * len(v))
    return float(v[lo:hi].mean())


def prob_improvement(a, b, n_boot=10000):
    """P(a > b) estimated by bootstrap over paired-by-index resampling.
    a, b are arrays of episode scores for two methods. Returns probability in
    [0,1] that a random draw from a exceeds a random draw from b (Agarwal et
    al.'s probability of improvement, simplified to per-regime)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    cnt = 0
    for _ in range(n_boot):
        cnt += (RNG.choice(a) > RNG.choice(b))
    return cnt / n_boot


# ----------------------------- IO ----------------------------- #
def read_eval(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append(dict(method=r["method"], regime=r["regime"],
                             train_seed=int(r["train_seed"]),
                             profit=float(r["profit"]),
                             stockout_rate=float(r["stockout_rate"]),
                             avg_inventory=float(r["avg_inventory"])))
    return rows


def read_curves(path):
    by = defaultdict(lambda: defaultdict(dict))   # method -> regime -> seed->curve
    raw = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with open(path) as f:
        for r in csv.DictReader(f):
            raw[r["method"]][r["regime"]][int(r["train_seed"])].append(
                (int(r["episode"]), float(r["profit"])))
    curves = defaultdict(lambda: defaultdict(dict))
    for m in raw:
        for rg in raw[m]:
            for sd, pairs in raw[m][rg].items():
                pairs.sort()
                curves[m][rg][sd] = np.array([p for _, p in pairs])
    return curves


# ----------------------------- analysis ----------------------------- #
def group(rows, *keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def conv_to_threshold(curve, threshold, window=20):
    sm = np.convolve(curve, np.ones(window) / window, mode="valid")
    hits = np.where(sm >= threshold)[0]
    return int(hits[0]) + window if len(hits) else len(curve)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default="results/raw")
    ap.add_argument("--outdir", default="results/tables")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    eval_rows = read_eval(os.path.join(args.indir, "eval_episodes.csv"))
    curves = read_curves(os.path.join(args.indir, "train_curves.csv"))

    methods = sorted({r["method"] for r in eval_rows})
    regimes = sorted({r["regime"] for r in eval_rows})

    # ---- Table 1: profit with CI + IQM ----
    by_mr = group(eval_rows, "method", "regime")
    t1 = []
    for (m, rg), rs in sorted(by_mr.items()):
        p = [r["profit"] for r in rs]
        lo, hi = bootstrap_ci(p)
        t1.append(dict(method=m, regime=rg, n=len(p),
                       mean=round(np.mean(p), 1), std=round(np.std(p), 1),
                       ci_lo=round(lo, 1), ci_hi=round(hi, 1),
                       iqm=round(iqm(p), 1)))
    write_csv(os.path.join(args.outdir, "table1_profit.csv"),
              ["method", "regime", "n", "mean", "std", "ci_lo", "ci_hi", "iqm"], t1)

    # ---- Table 2: inventory metrics ----
    t2 = []
    for (m, rg), rs in sorted(by_mr.items()):
        t2.append(dict(method=m, regime=rg,
                       fill_rate=round(1 - np.mean([r["stockout_rate"] for r in rs]), 4),
                       stockout_rate=round(np.mean([r["stockout_rate"] for r in rs]), 4),
                       avg_inventory=round(np.mean([r["avg_inventory"] for r in rs]), 1)))
    write_csv(os.path.join(args.outdir, "table2_metrics.csv"),
              ["method", "regime", "fill_rate", "stockout_rate", "avg_inventory"], t2)

    # ---- Table 3: convergence + warm start (learned methods) ----
    t3 = []
    for rg in regimes:
        sd_seeds = curves.get("standard-DQN", {}).get(rg, {})
        rs_seeds = curves.get("LP-Residual-DQN", {}).get(rg, {})
        if not sd_seeds or not rs_seeds:
            continue
        # shared threshold: 90% of better method's final, averaged over seeds
        sd_final = np.mean([np.mean(c[-50:]) for c in sd_seeds.values()])
        rs_final = np.mean([np.mean(c[-50:]) for c in rs_seeds.values()])
        thr = 0.9 * max(sd_final, rs_final)
        sd_conv = [conv_to_threshold(c, thr) for c in sd_seeds.values()]
        rs_conv = [conv_to_threshold(c, thr) for c in rs_seeds.values()]
        sd_warm = [np.mean(c[:20]) for c in sd_seeds.values()]
        rs_warm = [np.mean(c[:20]) for c in rs_seeds.values()]
        t3.append(dict(regime=rg, threshold=round(thr, 1),
                       sd_conv_mean=round(np.mean(sd_conv), 1),
                       rs_conv_mean=round(np.mean(rs_conv), 1),
                       speedup=round(np.mean(sd_conv) / max(np.mean(rs_conv), 1e-9), 2),
                       sd_warmstart=round(np.mean(sd_warm), 1),
                       rs_warmstart=round(np.mean(rs_warm), 1)))
    write_csv(os.path.join(args.outdir, "table3_convergence.csv"),
              ["regime", "threshold", "sd_conv_mean", "rs_conv_mean", "speedup",
               "sd_warmstart", "rs_warmstart"], t3)

    # ---- Table 4: summary (winner + mean rank per regime) ----
    t4 = []
    win_counts = defaultdict(int)
    for rg in regimes:
        means = {m: np.mean([r["profit"] for r in by_mr[(m, rg)]]) for m in methods
                 if (m, rg) in by_mr}
        ranked = sorted(means, key=means.get, reverse=True)
        winner = ranked[0]
        win_counts[winner] += 1
        row = dict(regime=rg, winner=winner)
        for m in methods:
            row[m] = round(means.get(m, float("nan")), 1)
        t4.append(row)
    write_csv(os.path.join(args.outdir, "table4_summary.csv"),
              ["regime", "winner"] + methods, t4)

    # ---- Table 5: bootstrap prob(LP-Residual > baseline) per regime ----
    t5 = []
    for rg in regimes:
        if ("LP-Residual-DQN", rg) not in by_mr:
            continue
        ours = [r["profit"] for r in by_mr[("LP-Residual-DQN", rg)]]
        row = dict(regime=rg)
        for m in methods:
            if m == "LP-Residual-DQN" or (m, rg) not in by_mr:
                continue
            other = [r["profit"] for r in by_mr[(m, rg)]]
            row[f"P(>{m})"] = round(prob_improvement(ours, other), 3)
        t5.append(row)
    cols5 = ["regime"] + [f"P(>{m})" for m in methods if m != "LP-Residual-DQN"]
    write_csv(os.path.join(args.outdir, "table5_significance.csv"), cols5, t5)

    # ---- console summary ----
    print("Wrote tables to", args.outdir)
    print("\nWin counts (profit):")
    for m, c in sorted(win_counts.items(), key=lambda x: -x[1]):
        print(f"  {m:18} {c}/{len(regimes)}")
    print("\nConvergence speedup (LP-Residual vs Standard DQN):")
    for r in t3:
        print(f"  {r['regime']:28} {r['speedup']}x  "
              f"(warm start {r['sd_warmstart']:.0f} -> {r['rs_warmstart']:.0f})")


def write_csv(path, cols, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
