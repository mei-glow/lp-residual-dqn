"""
run_grid.py
===========
SOURCE: Codex support.
The full experiment grid -> raw CSV.

GRID:
  methods : base-stock, safety-LP, bare-LP, standard-DQN, LP-Residual-DQN
            (random reported separately as a floor)
  regimes : stable, seasonal, increasing, shock,
            seasonal_increasing, seasonal_increasing_shock
  seeds   : 0..(n_seeds-1)  -- TRAINING seeds for the learned methods

For each (method, regime, train_seed) we train once (learned methods) and then
GREEDY-evaluate on a fixed set of EVAL seeds, recording per-eval-episode:
  profit, stockout_rate, avg_inventory.
We also store the per-episode TRAINING curve for the learned methods so
sample-efficiency / convergence can be computed in analyze.py.

OUTPUTS (results/raw/):
  eval_episodes.csv   one row per (method, regime, train_seed, eval_seed)
  train_curves.csv    one row per (method, regime, train_seed, episode)
  meta.json           run configuration

USAGE:
  python experiments/run_grid.py --episodes 800 --train-seeds 5 --eval-seeds 20
  python experiments/run_grid.py --quick      # tiny smoke grid

Baselines are deterministic given a seed, so we still evaluate them across the
eval seeds (their "train_seed" is a dummy 0) to get the same eval distribution.
"""

import sys, os, json, csv, argparse, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.train_lp_residual import train_lp_residual
from agents.train_dqn import train_standard_dqn, StandardDQNPolicy
from agents.lp_residual_agent import LPResidualPolicy
from experiments.runner import run_episode_metrics
from baselines.base_stock import BaseStockPolicy
from baselines.lp_only import LPOnlyPolicy

# fair per-regime baseline tuning (grid-searched on Day 3-5)
BS_S = {"stable": 40, "seasonal": 40, "increasing": 40, "shock": 50,
        "seasonal_increasing": 40, "seasonal_increasing_shock": 50}
SAFE = {"stable": 1.3, "seasonal": 1.4, "increasing": 1.2, "shock": 1.4,
        "seasonal_increasing": 1.6, "seasonal_increasing_shock": 1.6}

# ONE fixed config for our method across ALL regimes (no per-regime tuning)
RES_SAFETY = 1.3
RES_PENALTY = 0.2

REGIMES = ["stable", "seasonal", "increasing", "shock",
           "seasonal_increasing", "seasonal_increasing_shock"]
L = 2


def eval_policy(policy, regime, eval_seeds):
    """Return list of per-episode metric dicts over the eval seeds."""
    return [run_episode_metrics(policy, regime, L=L, seed=s) for s in eval_seeds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=800)
    ap.add_argument("--train-seeds", type=int, default=5)
    ap.add_argument("--eval-seeds", type=int, default=20)
    ap.add_argument("--outdir", default="results/raw")
    ap.add_argument("--quick", action="store_true",
                    help="tiny grid for a smoke test (overrides episodes/seeds)")
    args = ap.parse_args()

    if args.quick:
        args.episodes, args.train_seeds, args.eval_seeds = 60, 2, 5
        regimes = ["stable", "seasonal"]
    else:
        regimes = REGIMES

    train_seeds = list(range(args.train_seeds))
    eval_seeds = list(range(100, 100 + args.eval_seeds))  # disjoint from train

    os.makedirs(args.outdir, exist_ok=True)
    eval_path = os.path.join(args.outdir, "eval_episodes.csv")
    curve_path = os.path.join(args.outdir, "train_curves.csv")
    meta_path = os.path.join(args.outdir, "meta.json")

    eval_rows, curve_rows = [], []
    t0 = time.time()

    for regime in regimes:
        # ---- deterministic baselines: eval once (train_seed = -1 dummy) ----
        for name, pol in [
            ("base-stock", BaseStockPolicy(BS_S[regime])),
            ("safety-LP", LPOnlyPolicy(L=L, safety=SAFE[regime])),
            ("bare-LP", LPOnlyPolicy(L=L, safety=1.0)),
        ]:
            for m in eval_policy(pol, regime, eval_seeds):
                eval_rows.append(dict(method=name, regime=regime, train_seed=-1,
                                      **m))
        print(f"[{regime}] baselines done ({time.time()-t0:.0f}s)", flush=True)

        # ---- learned methods: train per seed, then eval ----
        for ts in train_seeds:
            # standard DQN
            sd_agent, sd_curve = train_standard_dqn(regime, L=L,
                                                    episodes=args.episodes, seed=ts)
            for m in eval_policy(StandardDQNPolicy(sd_agent), regime, eval_seeds):
                eval_rows.append(dict(method="standard-DQN", regime=regime,
                                      train_seed=ts, **m))
            for ep, val in enumerate(sd_curve):
                curve_rows.append(dict(method="standard-DQN", regime=regime,
                                       train_seed=ts, episode=ep, profit=float(val)))

            # LP-Residual DQN (fixed config)
            ctrl, rs_curve = train_lp_residual(regime, L=L, episodes=args.episodes,
                                               seed=ts, safety=RES_SAFETY,
                                               residual_penalty=RES_PENALTY)
            for m in eval_policy(LPResidualPolicy(ctrl), regime, eval_seeds):
                eval_rows.append(dict(method="LP-Residual-DQN", regime=regime,
                                      train_seed=ts, **m))
            for ep, val in enumerate(rs_curve):
                curve_rows.append(dict(method="LP-Residual-DQN", regime=regime,
                                       train_seed=ts, episode=ep, profit=float(val)))

            print(f"[{regime}] train_seed {ts} done ({time.time()-t0:.0f}s)", flush=True)

    # ---- write CSVs ----
    with open(eval_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "regime", "train_seed",
                                          "profit", "stockout_rate", "avg_inventory"])
        w.writeheader(); w.writerows(eval_rows)

    with open(curve_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "regime", "train_seed",
                                          "episode", "profit"])
        w.writeheader(); w.writerows(curve_rows)

    json.dump(dict(episodes=args.episodes, train_seeds=train_seeds,
                   eval_seeds=eval_seeds, regimes=regimes, lead_time=L,
                   res_safety=RES_SAFETY, res_penalty=RES_PENALTY,
                   base_stock_S=BS_S, safety_factor=SAFE,
                   wall_time_s=round(time.time()-t0, 1)),
              open(meta_path, "w"), indent=2)

    print(f"\nDONE in {time.time()-t0:.0f}s")
    print(f"  {len(eval_rows)} eval rows  -> {eval_path}")
    print(f"  {len(curve_rows)} curve rows -> {curve_path}")
    print(f"  meta -> {meta_path}")


if __name__ == "__main__":
    main()
