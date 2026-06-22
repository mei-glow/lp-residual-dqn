"""
ablation.py
===========
SOURCE: Self-written.
Two ablations that answer the two questions:

  A) LEAD TIME  (L in {0,1,2,3})
     Tests the central mechanism: the LP base earns its keep because it plans
     around the lead time. At L=0 the LP collapses toward a one-step newsvendor,
     so the LP-Residual advantage over Standard DQN should SHRINK; as L grows it
     should GROW. Confirming this trend shows *why* the method works, not just
     that it works.

  B) RESIDUAL RANGE  (Delta_max in {5,15,30})
     The key sanity check. At Delta_max=30 (=Q_max) the residual can produce ANY
     order, so LP-Residual degenerates into Standard-DQN-with-q_LP-in-state.
     If small Delta_max trains faster / better than Delta_max=30, the benefit
     comes from the DECOMPOSITION (shrinking the search space), not merely from
     adding q_LP as a feature. This separates "policy decomposition" from
     "one extra input".

OUTPUTS (results/ablation/):
  ablation_leadtime.csv      per (regime, L, method): mean profit, conv, warmstart
  ablation_residual.csv      per (regime, Delta_max): mean profit, conv
  fig_ablation.png           two-panel summary figure

USAGE:
  python experiments/ablation.py                       # 3 seeds, defaults
  python experiments/ablation.py --train-seeds 5 --episodes 1000
  python experiments/ablation.py --regimes seasonal shock   # subset, faster
"""

import sys, os, csv, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from envs.inventory_env import InventoryEnv
from agents.dqn import DQNAgent
from agents.lp_residual_agent import (LPResidualController, LPResidualPolicy,
                                      RESIDUAL_DELTAS)
from agents.train_dqn import train_standard_dqn, StandardDQNPolicy
from agents.train_lp_residual import train_lp_residual
from experiments.runner import run_episode

RES_SAFETY, RES_PENALTY = 1.3, 0.2
ALL_REGIMES = ["stable", "seasonal", "increasing", "shock",
               "seasonal_increasing", "seasonal_increasing_shock"]


def conv_to(curve, thr, window=20):
    sm = np.convolve(curve, np.ones(window) / window, mode="valid")
    h = np.where(sm >= thr)[0]
    return (int(h[0]) + window) if len(h) else len(curve)


# ---- custom residual training with a configurable Delta_max ---- #
def make_residual_deltas(delta_max):
    """Symmetric residual set with step 5 up to delta_max."""
    step = 5
    ks = list(range(-delta_max, delta_max + 1, step))
    return tuple(ks)


def train_residual_custom(regime, deltas, L=2, episodes=600, seed=0,
                          safety=RES_SAFETY, penalty=RES_PENALTY,
                          reward_scale=0.01):
    """Like train_lp_residual but with a custom residual action set (for the
    Delta_max ablation). Returns (controller, curve)."""
    import agents.lp_residual_agent as lra
    env = InventoryEnv(regime=regime, L=L)
    n = len(deltas)
    agent = DQNAgent(obs_dim=7, n_actions=n,
                     eps_decay_episodes=int(0.4 * episodes), seed=seed)
    ctrl = LPResidualController(W=12, L=L, safety=safety, Q_max=env.Q_max,
                                n_residual=n, agent=agent, seed=seed)
    ctrl.deltas = deltas                      # override action set
    curve = []
    for ep in range(episodes):
        env.reset(seed=seed + 1000 + ep)
        obs, q_lp = ctrl.obs_and_lp(env)
        eps = agent.epsilon(ep)
        done, prof = False, 0.0
        while not done:
            ridx = agent.select_action(obs, eps)
            _, r, term, trunc, _ = ctrl.step_with_residual(env, ridx, q_lp)
            done = term or trunc
            if not done:
                nobs, nq = ctrl.obs_and_lp(env)
            else:
                nobs, nq = obs, 0.0
            shaped = r - penalty * abs(deltas[ridx])
            agent.store(obs, ridx, shaped * reward_scale, nobs, done)
            agent.train_step()
            obs, q_lp = nobs, nq
            prof += r
        curve.append(prof)
    return ctrl, np.array(curve)


def ablation_leadtime(regimes, seeds, episodes, outdir):
    rows = []
    for regime in regimes:
        for L in [0, 1, 2, 3]:
            sd_profits, rs_profits = [], []
            sd_convs, rs_convs = [], []
            sd_warms, rs_warms = [], []
            for sd in seeds:
                sda, sdc = train_standard_dqn(regime, L=L, episodes=episodes, seed=sd)
                ctrl, rsc = train_lp_residual(regime, L=L, episodes=episodes, seed=sd,
                                              safety=RES_SAFETY, residual_penalty=RES_PENALTY)
                ev = list(range(100, 110))
                sd_profits.append(np.mean([run_episode(StandardDQNPolicy(sda), regime, L=L, seed=s) for s in ev]))
                rs_profits.append(np.mean([run_episode(LPResidualPolicy(ctrl), regime, L=L, seed=s) for s in ev]))
                thr = 0.9 * max(np.mean(sdc[-50:]), np.mean(rsc[-50:]))
                sd_convs.append(conv_to(sdc, thr)); rs_convs.append(conv_to(rsc, thr))
                sd_warms.append(np.mean(sdc[:20])); rs_warms.append(np.mean(rsc[:20]))
            rows.append(dict(regime=regime, L=L,
                             sd_profit=round(np.mean(sd_profits), 1),
                             rs_profit=round(np.mean(rs_profits), 1),
                             profit_gap=round(np.mean(rs_profits) - np.mean(sd_profits), 1),
                             speedup=round(np.mean(sd_convs) / max(np.mean(rs_convs), 1e-9), 2),
                             rs_warmstart=round(np.mean(rs_warms), 1)))
            print(f"  [leadtime] {regime} L={L}: gap={rows[-1]['profit_gap']:+.0f} "
                  f"speedup={rows[-1]['speedup']}x", flush=True)
    write_csv(os.path.join(outdir, "ablation_leadtime.csv"),
              ["regime", "L", "sd_profit", "rs_profit", "profit_gap", "speedup", "rs_warmstart"],
              rows)
    return rows


def ablation_residual(regimes, seeds, episodes, outdir):
    rows = []
    for regime in regimes:
        for dmax in [5, 15, 30]:
            deltas = make_residual_deltas(dmax)
            profits, convs = [], []
            for sd in seeds:
                ctrl, curve = train_residual_custom(regime, deltas, L=2,
                                                    episodes=episodes, seed=sd)
                ev = list(range(100, 110))
                profits.append(np.mean([run_episode(LPResidualPolicy(ctrl), regime, L=2, seed=s) for s in ev]))
                thr = 0.9 * np.mean(curve[-50:])
                convs.append(conv_to(curve, thr))
            rows.append(dict(regime=regime, delta_max=dmax, n_actions=len(deltas),
                             profit=round(np.mean(profits), 1),
                             conv=round(np.mean(convs), 1)))
            note = " (=Standard DQN w/ q_LP)" if dmax == 30 else ""
            print(f"  [residual] {regime} Dmax={dmax}: profit={rows[-1]['profit']:.0f} "
                  f"conv={rows[-1]['conv']:.0f}{note}", flush=True)
    write_csv(os.path.join(outdir, "ablation_residual.csv"),
              ["regime", "delta_max", "n_actions", "profit", "conv"], rows)
    return rows


def make_figure(lt_rows, rs_rows, outdir):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
    # panel A: speedup vs lead time, averaged over regimes
    Ls = [0, 1, 2, 3]
    spd = [np.mean([r["speedup"] for r in lt_rows if r["L"] == L]) for L in Ls]
    gap = [np.mean([r["profit_gap"] for r in lt_rows if r["L"] == L]) for L in Ls]
    a1.plot(Ls, spd, "o-", color="#d32f2f", lw=2, label="speedup vs Std-DQN")
    a1.axhline(1.0, color="k", ls="--", lw=1)
    a1.set_xlabel("Lead time L"); a1.set_ylabel("Convergence speedup (x)")
    a1.set_title("Ablation A: lead time\n(LP base matters more as L grows)")
    a1.set_xticks(Ls); a1.grid(alpha=0.3); a1.legend()

    # panel B: Delta_max effect, averaged over regimes
    dmaxes = [5, 15, 30]
    prof = [np.mean([r["profit"] for r in rs_rows if r["delta_max"] == d]) for d in dmaxes]
    conv = [np.mean([r["conv"] for r in rs_rows if r["delta_max"] == d]) for d in dmaxes]
    x = np.arange(len(dmaxes))
    a2b = a2.twinx()
    a2.bar(x - 0.2, prof, 0.4, color="#d32f2f", label="profit")
    a2b.bar(x + 0.2, conv, 0.4, color="#2196f3", label="episodes to converge")
    a2.set_xticks(x); a2.set_xticklabels([f"\u0394max={d}" + ("\n(=Std-DQN)" if d == 30 else "") for d in dmaxes])
    a2.set_ylabel("Profit", color="#d32f2f"); a2b.set_ylabel("Episodes to converge", color="#2196f3")
    a2.set_title("Ablation B: residual range\n(small range = decomposition benefit)")
    a2.set_ylim(min(prof) - 100, max(prof) + 100)
    fig.tight_layout()
    p = os.path.join(outdir, "fig_ablation.png")
    fig.savefig(p, dpi=130); plt.close(fig)
    return p


def write_csv(path, cols, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-seeds", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--regimes", nargs="+", default=None,
                    help="subset of regimes (default: all 6)")
    ap.add_argument("--outdir", default="results/ablation")
    ap.add_argument("--only", choices=["leadtime", "residual"], default=None)
    args = ap.parse_args()

    regimes = args.regimes or ALL_REGIMES
    seeds = list(range(args.train_seeds))
    os.makedirs(args.outdir, exist_ok=True)

    print(f"Ablations: regimes={regimes} seeds={seeds} episodes={args.episodes}")
    lt_rows, rs_rows = [], []
    if args.only in (None, "leadtime"):
        print("\n=== Ablation A: lead time L in {0,1,2,3} ===")
        lt_rows = ablation_leadtime(regimes, seeds, args.episodes, args.outdir)
    if args.only in (None, "residual"):
        print("\n=== Ablation B: residual range Delta_max in {5,15,30} ===")
        rs_rows = ablation_residual(regimes, seeds, args.episodes, args.outdir)

    if lt_rows and rs_rows:
        p = make_figure(lt_rows, rs_rows, args.outdir)
        print(f"\nFigure -> {p}")
    print("Done. CSVs in", args.outdir)


if __name__ == "__main__":
    main()
