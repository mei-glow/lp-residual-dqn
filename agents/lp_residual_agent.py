"""
lp_residual_agent.py
====================
SOURCE: Self-written.

IDEA: decompose the order into an LP base plan plus a learned residual correction:
        q_t = clip( q*_LP,t + delta_q_t , 0 , Q_max )
The LP (agents/lp_oracle.py) handles the deterministic structure under the
forecast, including how far ahead to order given the lead time. The DQN learns
ONLY the residual delta_q over a small set:
        Delta_A = {-15,-10,-5,0,+5,+10,+15}   (7 residual actions)
This shrinks the effective search space vs Standard DQN (which must learn the
full order from scratch) and is why we expect faster convergence.

KEY DIFFERENCE from Standard DQN in code:
  - the agent's chosen index maps to a RESIDUAL, not a full order;
  - the observation's q_lp slot is filled with the live LP recommendation
    (Standard DQN leaves it 0), so the agent sees what it is correcting.

The underlying DQNAgent (network, replay, target net, epsilon) is REUSED
unchanged from agents/dqn.py, only the action semantics and the state differ.
"""

import numpy as np

from agents.dqn import DQNAgent
from agents.lp_oracle import LPOracle

# residual action set (index -> delta added to the LP base order)
RESIDUAL_DELTAS = (-15, -10, -5, 0, 5, 10, 15)


class LPResidualController:
    """Couples an LPOracle with a DQNAgent over residual actions.

    Provides:
      - obs_and_lp(env)         -> (observation with live q_lp, base q_LP)
      - apply(env, idx, q_lp)   -> steps env with the clipped final order,
                                   returns the standard gym step tuple
    Training and greedy use are driven by train_lp_residual / LPResidualPolicy.
    """

    def __init__(self, W=12, L=2, safety=1.0,
                 Q_max=30, n_residual=7, agent=None, seed=0):
        # n_residual defaults to the standard 7-action set; the ablation may
        # pass a different size and then override self.deltas afterwards.
        self.oracle = LPOracle(W=W, L=L, Q_max=Q_max)
        self.W, self.safety, self.Q_max = W, safety, Q_max
        self.deltas = RESIDUAL_DELTAS if n_residual == len(RESIDUAL_DELTAS) \
            else tuple(range(-5 * (n_residual // 2), 5 * (n_residual // 2) + 1, 5))
        self.agent = agent or DQNAgent(obs_dim=7, n_actions=n_residual, seed=seed)

    def base_order(self, env):
        """LP base recommendation q*_LP for the current env state."""
        d_bar = env.forecast(safety=self.safety)
        forecast = [d_bar] * self.W
        return self.oracle.solve(env.I, list(env.pipeline), forecast)

    def obs_and_lp(self, env):
        q_lp = self.base_order(env)
        obs = env._get_obs(q_lp=float(q_lp))    # q_lp lives in the state vector
        return obs, q_lp

    def final_order(self, q_lp, residual_idx):
        """clip(q_LP + delta, 0, Q_max), snapped to the env action grid {0..30 step5}."""
        delta = self.deltas[residual_idx]
        q = int(np.clip(q_lp + delta, 0, self.Q_max))
        # snap to the discrete order grid the env understands
        return min(range(0, self.Q_max + 5, 5), key=lambda a: abs(a - q))

    def step_with_residual(self, env, residual_idx, q_lp):
        """Translate residual -> full order index, then step the env."""
        order_qty = self.final_order(q_lp, residual_idx)
        action_idx = env.action_map.index(order_qty)
        return env.step(action_idx, q_lp=float(q_lp))


class LPResidualPolicy:
    """Greedy wrapper so a trained controller plugs into runner.run_episode."""

    name = "LP-Residual-DQN"

    def __init__(self, controller):
        self.c = controller

    def act(self, env):
        obs, q_lp = self.c.obs_and_lp(env)
        residual_idx = self.c.agent.greedy_action(obs)
        order_qty = self.c.final_order(q_lp, residual_idx)
        return env.action_map.index(order_qty)
