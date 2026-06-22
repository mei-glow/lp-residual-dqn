"""
calibrate.py
============
SOURCE: Self-written.

Runs full 60-day episodes per regime under random / tuned base-stock / bare LP /
safety LP on the SAME seeds, averages episode profit, and checks the verified
hierarchy:
  (A) bare LP  <  best base-stock                 (LP base is imperfect)
  (B) safety LP  >  bare LP                        (static tuning helps...)
  (C) safety LP does NOT uniformly beat base-stock (...but is too blunt)
(A)+(B)+(C) = the ideal motivation for a state-dependent learned residual.

Run:  cd project && python experiments/calibrate.py
"""

import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.runner import run_episode
from baselines.base_stock import BaseStockPolicy, tune_base_stock
from baselines.lp_only import LPOnlyPolicy, tune_safety


class RandomPolicy:
    name = "random"
    def __init__(self, n=7, seed=0):
        self.rng = np.random.RandomState(seed)
        self.n = n
    def act(self, env):
        return int(self.rng.randint(self.n))


def avg_profit(policy, regime, seeds, L=2):
    return float(np.mean([run_episode(policy, regime, seed=sd, L=L) for sd in seeds]))


def main():
    L = 2
    seeds = list(range(20))
    regimes = ["stable", "seasonal", "increasing", "shock"]

    print(f"Calibration  (L={L}, {len(seeds)} seeds, 60-day episodes)")
    print("=" * 78)
    print(f"{'regime':12} {'random':>9} {'base-stock':>16} {'bare LP':>10} {'safety LP':>13}")
    print("-" * 78)

    summary = {}
    for regime in regimes:
        rnd = avg_profit(RandomPolicy(seed=0), regime, seeds, L=L)
        bs_S, bs_m = tune_base_stock(regime, seeds, run_episode, L=L)
        bare = avg_profit(LPOnlyPolicy(L=L, safety=1.0), regime, seeds, L=L)
        safe_lvl, safe_m = tune_safety(regime, seeds, run_episode, L=L)

        summary[regime] = dict(random=rnd, base_stock=bs_m, bs_S=bs_S,
                               bare_lp=bare, safety_lp=safe_m, safety_lvl=safe_lvl)
        print(f"{regime:12} {rnd:9.0f} {bs_m:11.0f}(S={bs_S:>2}) "
              f"{bare:10.0f} {safe_m:10.0f}(x{safe_lvl})")

    print("=" * 78)
    print("\nHierarchy checks (non-stationary regimes seasonal/increasing/shock):")
    print("-" * 78)
    a_all = b_all = True
    blunt_seen = False
    for regime in ["seasonal", "increasing", "shock"]:
        s = summary[regime]
        a = s["bare_lp"] < s["base_stock"]
        b = s["safety_lp"] > s["bare_lp"]
        c_blunt = s["safety_lp"] <= s["base_stock"]
        a_all &= a; b_all &= b; blunt_seen |= c_blunt
        gap = s["base_stock"] - s["safety_lp"]
        print(f"{regime:12}  (A) bare<BS: {str(a):5} ({s['bare_lp']:.0f}<{s['base_stock']:.0f})   "
              f"(B) safety>bare: {str(b):5} ({s['safety_lp']:.0f}>{s['bare_lp']:.0f})   "
              f"gap to BS: {gap:+.0f}")

    print("-" * 78)
    if a_all and b_all and blunt_seen:
        print("HIERARCHY CONFIRMED (ideal motivation):")
        print("  - LP base meaningful but imperfect (A).")
        print("  - Static safety factor helps but is blunt (B,C): on seasonal/shock")
        print("    it still trails the best fixed base-stock.")
        print("  => A STATE-DEPENDENT learned residual is needed. Proceed to DQN.")
    else:
        print("Hierarchy partially confirmed; inspect numbers and Sec 8.3 levers.")
    return summary


if __name__ == "__main__":
    main()
