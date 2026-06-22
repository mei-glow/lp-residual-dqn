"""
run_all_regimes.py
==================
SOURCE: Self-written.
Runs ALL SIX regimes with ONE fixed LP-Residual configuration (no per-regime
tuning of our method) and prints a single summary table. This is the honest
benchmark: same agent config everywhere, baselines tuned per regime (which only
makes the bar harder for us).

USAGE:
  python experiments/run_all_regimes.py [episodes] [eval_seeds] [penalty] [res_safety]

EXAMPLES:
  python experiments/run_all_regimes.py                 # 500 ep, 20 seeds, pen 0.2, safety 1.3
  python experiments/run_all_regimes.py 800 20 0.2 1.3  # 800 ep
  python experiments/run_all_regimes.py 1000 30 0.2 1.3 # heavier run

NOTE: trains 2 agents per regime x 6 regimes = 12 trainings. Progress is printed per regime.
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

# per-regime BASELINE tuning (fair: base-stock tunes S, safety-LP tunes factor)
BS_S = {"stable": 40, "seasonal": 40, "increasing": 40, "shock": 50,
        "seasonal_increasing": 40, "seasonal_increasing_shock": 50}
SAFE = {"stable": 1.3, "seasonal": 1.4, "increasing": 1.2, "shock": 1.4,
        "seasonal_increasing": 1.6, "seasonal_increasing_shock": 1.6}

REGIMES = ["stable", "seasonal", "increasing", "shock",
           "seasonal_increasing", "seasonal_increasing_shock"]


def conv_speed(curve, threshold, window=20):
    """Episodes for the smoothed training curve to first reach an ABSOLUTE
    profit `threshold`. Shared threshold (90% of the better method's final) so
    Standard DQN and LP-Residual sit on the same yardstick.

    The returned value is episodes ELAPSED, accounting for the smoothing window:
    a smoothed point at index i summarizes episodes [i, i+window), so the first
    qualifying point at index i means the threshold was reached by episode
    i+window. This avoids a misleading '0' for an agent (like LP-Residual) whose
    very first window already clears the bar thanks to the LP warm start.
    Returns len(curve) if never reached.
    """
    sm = np.convolve(curve, np.ones(window) / window, mode="valid")
    hits = np.where(sm >= threshold)[0]
    return int(hits[0]) + window if len(hits) else len(curve)


def main():
    episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    penalty = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
    res_safety = float(sys.argv[4]) if len(sys.argv) > 4 else 1.3
    seeds = list(range(n_seeds))

    print(f"\nFIXED LP-Residual config for ALL regimes:")
    print(f"  episodes={episodes}  eval_seeds={n_seeds}  "
          f"penalty={penalty}  res_safety={res_safety}")
    print("=" * 90)

    results = []
    for regime in REGIMES:
        print(f"\n[{regime}] baselines + training 2 agents ...", flush=True)
        bs = np.mean([run_episode(BaseStockPolicy(BS_S[regime]), regime, seed=s) for s in seeds])
        sf = np.mean([run_episode(LPOnlyPolicy(L=2, safety=SAFE[regime]), regime, seed=s) for s in seeds])

        sd_agent, sd_curve = train_standard_dqn(regime, episodes=episodes, seed=0)
        sd = np.mean([run_episode(StandardDQNPolicy(sd_agent), regime, seed=s) for s in seeds])

        ctrl, rs_curve = train_lp_residual(regime, episodes=episodes, seed=0,
                                           safety=res_safety, residual_penalty=penalty)
        rs = np.mean([run_episode(LPResidualPolicy(ctrl), regime, seed=s) for s in seeds])

        # shared absolute threshold: 90% of the better method's final profit
        sd_final = np.mean(sd_curve[-50:])
        rs_final = np.mean(rs_curve[-50:])
        threshold = 0.9 * max(sd_final, rs_final)
        # initial profit (avg of first 20 eps) shows the LP warm-start advantage
        sd_init = float(np.mean(sd_curve[:20]))
        rs_init = float(np.mean(rs_curve[:20]))

        results.append(dict(regime=regime, bs=bs, sf=sf, sd=sd, rs=rs,
                            conv_sd=conv_speed(sd_curve, threshold),
                            conv_rs=conv_speed(rs_curve, threshold),
                            sd_init=sd_init, rs_init=rs_init, threshold=threshold))
        print(f"  base-stock={bs:.0f}  safety-LP={sf:.0f}  std-DQN={sd:.0f}  LP-Resid={rs:.0f}")

    # ---- summary ----
    print("\n" + "=" * 90)
    print("SUMMARY (greedy episode profit, mean over seeds)")
    print("=" * 90)
    print(f"{'regime':28} {'base-stk':>9} {'safe-LP':>9} {'std-DQN':>9} "
          f"{'LP-Res':>9} {'winner':>12}")
    print("-" * 90)
    wins = 0
    for r in results:
        vals = {"base-stock": r["bs"], "safety-LP": r["sf"],
                "std-DQN": r["sd"], "LP-Resid": r["rs"]}
        w = max(vals, key=vals.get)
        wins += (w == "LP-Resid")
        print(f"{r['regime']:28} {r['bs']:9.0f} {r['sf']:9.0f} {r['sd']:9.0f} "
              f"{r['rs']:9.0f} {w:>12}")
    print("-" * 90)
    print(f"LP-Residual wins {wins}/{len(results)} regimes on profit.")

    print(f"\nSAMPLE EFFICIENCY (episodes to reach a SHARED profit threshold,")
    print(f"= 90% of the better method's final; lower=better)")
    print("-" * 78)
    print(f"{'regime':28} {'std-DQN':>9} {'LP-Res':>9} {'faster?':>9} "
          f"{'speedup':>9}")
    faster = 0
    for r in results:
        better = r["conv_rs"] < r["conv_sd"]
        faster += better
        speed = (r["conv_sd"] / r["conv_rs"]) if r["conv_rs"] > 0 else float("inf")
        speed_s = f"{speed:.1f}x" if r["conv_rs"] > 0 else "inf"
        print(f"{r['regime']:28} {r['conv_sd']:9d} {r['conv_rs']:9d} "
              f"{'yes' if better else 'no':>9} {speed_s:>9}")
    print("-" * 78)
    print(f"LP-Residual converges faster in {faster}/{len(results)} regimes.")

    print(f"\nWARM START (avg profit of FIRST 20 training episodes):")
    print(f"shows the LP base gives LP-Residual a head start vs learning from zero")
    print("-" * 60)
    print(f"{'regime':28} {'std-DQN':>10} {'LP-Res':>10}")
    for r in results:
        print(f"{r['regime']:28} {r['sd_init']:10.0f} {r['rs_init']:10.0f}")


if __name__ == "__main__":
    main()
