"""
run_final.py
============
SOURCE: Self-written.
Trains Standard DQN and LP-Residual DQN on ONE regime,
greedy-evaluates all methods on the same seeds, prints the table.

USAGE:
  python experiments/run_final.py <regime> [episodes] [eval_seeds] [penalty]

EXAMPLES:
  python experiments/run_final.py seasonal              # 500 ep, 20 seeds, pen 0.2
  python experiments/run_final.py seasonal 800          # 800 ep
  python experiments/run_final.py increasing 1000 30 0.6  # 1000 ep, 30 seeds, penalty 0.6

Run one regime per command (each trains 2 agents; 1000 ep).
"""

import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.train_lp_residual import train_lp_residual
from agents.train_dqn import train_standard_dqn, StandardDQNPolicy
from agents.lp_residual_agent import LPResidualPolicy
from experiments.runner import run_episode
from baselines.base_stock import BaseStockPolicy
from baselines.lp_only import LPOnlyPolicy

# best per-regime baselines (tuned by grid search, like base-stock's S).
# Tuning a baseline per regime is fair: the classical policies get the same.
BS_S   = {"stable": 40, "seasonal": 40, "increasing": 40, "shock": 50,
          "seasonal_increasing": 40, "seasonal_increasing_shock": 50}
SAFE   = {"stable": 1.3, "seasonal": 1.4, "increasing": 1.2, "shock": 1.4,
          "seasonal_increasing": 1.6, "seasonal_increasing_shock": 1.6}

# OUR METHOD uses ONE fixed configuration across ALL regimes (no per-regime
# tuning). This is the honest setting: the agent does not know which regime it
# is in. Override from the command line if you want to sweep.
RES_SAFETY_FIXED = 1.3      # LP base safety inside the residual agent
RES_PENALTY_FIXED = 0.2     # residual regularization (toward delta=0)


def main():
    regime = sys.argv[1] if len(sys.argv) > 1 else "seasonal"
    episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    n_seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    # optional overrides for sweeping; default to the FIXED honest config
    penalty = float(sys.argv[4]) if len(sys.argv) > 4 else RES_PENALTY_FIXED
    res_safety = float(sys.argv[5]) if len(sys.argv) > 5 else RES_SAFETY_FIXED
    seeds = list(range(n_seeds))

    print(f"\nRegime={regime}  episodes={episodes}  eval_seeds={n_seeds}  "
          f"res_safety={res_safety}  residual_penalty={penalty}")
    print("=" * 64)

    # --- baselines (no training) ---
    bs = np.mean([run_episode(BaseStockPolicy(BS_S[regime]), regime, seed=s) for s in seeds])
    sf = np.mean([run_episode(LPOnlyPolicy(L=2, safety=SAFE[regime]), regime, seed=s) for s in seeds])

    # --- standard DQN ---
    print("training Standard DQN ...", flush=True)
    sd_agent, sd_curve = train_standard_dqn(regime, episodes=episodes, seed=0)
    sd = np.mean([run_episode(StandardDQNPolicy(sd_agent), regime, seed=s) for s in seeds])

    # --- LP-Residual DQN (ONE fixed config across all regimes) ---
    print("training LP-Residual DQN ...", flush=True)
    ctrl, rs_curve = train_lp_residual(regime, episodes=episodes, seed=0,
                                       safety=res_safety, residual_penalty=penalty)
    rs = np.mean([run_episode(LPResidualPolicy(ctrl), regime, seed=s) for s in seeds])

    vals = {"base-stock": bs, "safety-LP": sf, "std-DQN": sd, "LP-Resid": rs}
    winner = max(vals, key=vals.get)

    print("\nGreedy episode profit (mean over seeds):")
    print("-" * 64)
    for k, v in vals.items():
        tag = "  <-- WINNER" if k == winner else ""
        star = "  (ours)" if k == "LP-Resid" else ""
        print(f"  {k:14} {v:8.0f}{star}{tag}")
    print("-" * 64)

    # sample-efficiency proxy (RQ2): episodes to reach 90% of own final profit
    def conv_speed(curve):
        final = np.mean(curve[-50:])
        target = 0.9 * final
        # smoothed curve
        sm = np.convolve(curve, np.ones(20) / 20, mode="valid")
        hit = np.argmax(sm >= target)
        return hit if sm[hit] >= target else len(curve)

    print(f"\nConvergence (episodes to reach 90% of final profit, RQ2):")
    print(f"  Standard DQN : {conv_speed(sd_curve)}")
    print(f"  LP-Residual  : {conv_speed(rs_curve)}")
    print(f"  (lower = more sample-efficient)")


if __name__ == "__main__":
    main()
