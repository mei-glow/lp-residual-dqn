"""
train_lp_residual.py
====================
SOURCE: Self-written.

Trains the LP-Residual controller: at each step the LP proposes q_LP, the DQN
picks a residual delta, the env executes clip(q_LP+delta). The agent's
observation carries the live q_LP so it learns context-dependent corrections.

Mirrors train_standard_dqn (same DQNAgent, same reward scaling, same episode
budget) so the ONLY differences are (a) residual action semantics and (b) q_LP
in the state, making the comparison a clean test of the decomposition itself.

For evaluation I re-run the LP at each greedy step (LPResidualPolicy), so the
state the agent sees at eval matches the state it saw at train time.
"""

import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.inventory_env import InventoryEnv
from agents.dqn import DQNAgent
from agents.lp_residual_agent import LPResidualController, LPResidualPolicy, RESIDUAL_DELTAS


def train_lp_residual(regime, L=2, T=60, episodes=500, seed=0, W=12,
                      safety=1.0, reward_scale=0.01, residual_penalty=0.0,
                      verbose=False):
    """Train and return (controller, profit_curve) in true reward units.

    residual_penalty: a small cost (in TRUE reward units) per unit of |delta|
        applied ONLY to the stored training reward, not the reported profit.
        This biases the agent toward delta=0 (trust the LP) unless a correction
        earns more than it costs -- a standard residual-RL regularizer that
        keeps the learned policy close to the strong base (Johannink et al.,
        2019). It is NOT added to evaluation profit, so reported numbers remain
        the true environment objective.
    """
    env = InventoryEnv(regime=regime, L=L, T=T)
    agent = DQNAgent(obs_dim=7, n_actions=len(RESIDUAL_DELTAS),
                     eps_decay_episodes=int(0.4 * episodes), seed=seed)
    ctrl = LPResidualController(W=W, L=L, safety=safety,
                                Q_max=env.Q_max, agent=agent, seed=seed)

    curve = []
    for ep in range(episodes):
        env.reset(seed=seed + 1000 + ep)
        obs, q_lp = ctrl.obs_and_lp(env)       # state includes live q_LP
        eps = agent.epsilon(ep)
        done, ep_profit = False, 0.0
        while not done:
            ridx = agent.select_action(obs, eps)               # choose residual
            (next_obs_raw, r, term, trunc, info) = ctrl.step_with_residual(env, ridx, q_lp)
            done = term or trunc
            # build the NEXT observation with its own fresh LP recommendation
            if not done:
                next_obs, next_q_lp = ctrl.obs_and_lp(env)
            else:
                next_obs, next_q_lp = next_obs_raw, 0.0
            # shaped reward for LEARNING only (keeps agent near the LP base)
            shaped = r - residual_penalty * abs(RESIDUAL_DELTAS[ridx])
            agent.store(obs, ridx, shaped * reward_scale, next_obs, done)
            agent.train_step()
            obs, q_lp = next_obs, next_q_lp
            ep_profit += r                      # report TRUE profit (unshaped)
        curve.append(ep_profit)
        if verbose and (ep + 1) % 50 == 0:
            print(f"  ep {ep+1:4d}  eps={eps:.2f}  profit(last50)={np.mean(curve[-50:]):7.1f}")
    return ctrl, np.array(curve)


if __name__ == "__main__":
    from experiments.runner import run_episode
    from baselines.base_stock import BaseStockPolicy
    from baselines.lp_only import LPOnlyPolicy, SafetyLPPolicy

    seeds = list(range(20))
    print("Smoke: LP-Residual on 'stable', 300 ep")
    ctrl, _ = train_lp_residual("stable", episodes=300, seed=0, verbose=True)
    pol = LPResidualPolicy(ctrl)
    res = np.mean([run_episode(pol, "stable", seed=s) for s in seeds])
    bs = np.mean([run_episode(BaseStockPolicy(40), "stable", seed=s) for s in seeds])
    print(f"\nLP-Residual : {res:.0f}")
    print(f"base-stock  : {bs:.0f}")
    print(f"gap         : {res-bs:+.0f}")
