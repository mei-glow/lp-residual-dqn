"""
train_dqn.py
============
SOURCE: Self-written (training loop adapted from CleanRL's structure).

Trains a Standard DQN on the inventory env and returns the trained agent plus
the per-episode profit curve. "Standard DQN" here = full-order action space,
state with q_lp held at 0 (the agent does not see the LP). This is the baseline
the LP-Residual agent must beat on sample efficiency and/or profit.

StandardDQNPolicy wraps a trained agent so it satisfies the .act(env) interface
used by experiments/runner.py, so it is evaluated exactly like the baselines.
"""

import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.inventory_env import InventoryEnv
from agents.dqn import DQNAgent


def train_standard_dqn(regime, L=2, T=60, episodes=500, seed=0,
                       noise_std=1.0, reward_scale=0.01, verbose=False):
    """Train and return (agent, profit_curve).

    profit_curve[i] = total (behaviour-policy) profit of training episode i,
    reported in TRUE (unscaled) reward units.

    reward_scale: transitions are stored with reward*reward_scale. Per-step
    rewards here are ~100, which inflates Q-targets and destabilizes Adam;
    scaling to ~1 is standard practice and (verified) closes most of the gap to
    the classical baseline. The proposal's Sec 8.3 calibration explicitly flags
    "check reward scale" for exactly this reason (Henderson et al., 2018).
    """
    env = InventoryEnv(regime=regime, L=L, T=T, noise_std=noise_std)
    obs_dim = env.observation_space.shape[0]      # 7
    n_actions = env.action_space.n                # 7
    agent = DQNAgent(obs_dim=obs_dim, n_actions=n_actions,
                     eps_decay_episodes=int(0.4 * episodes), seed=seed)

    curve = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + 1000 + ep)   # varied stream per episode
        eps = agent.epsilon(ep)
        done, ep_profit = False, 0.0
        while not done:
            a = agent.select_action(obs, eps)
            next_obs, r, term, trunc, _ = env.step(a)   # q_lp defaults to 0
            done = term or trunc
            agent.store(obs, a, r * reward_scale, next_obs, done)  # SCALED
            agent.train_step()
            obs = next_obs
            ep_profit += r                          # accumulate TRUE reward
        curve.append(ep_profit)
        if verbose and (ep + 1) % 50 == 0:
            recent = np.mean(curve[-50:])
            print(f"  ep {ep+1:4d}  eps={eps:.2f}  profit(last50 avg)={recent:7.1f}")
    return agent, np.array(curve)


class StandardDQNPolicy:
    """Greedy wrapper so a trained agent plugs into runner.run_episode."""

    name = "standard-DQN"

    def __init__(self, agent):
        self.agent = agent

    def act(self, env):
        # rebuild the observation the agent expects (q_lp = 0 for standard DQN)
        obs = env._get_obs(q_lp=0.0)
        return self.agent.greedy_action(obs)


if __name__ == "__main__":
    # quick smoke training on the easy regime to confirm learning happens
    print("Smoke train: standard DQN on 'stable', 200 episodes")
    agent, curve = train_standard_dqn("stable", episodes=200, seed=0, verbose=True)
    first = float(np.mean(curve[:20]))
    last = float(np.mean(curve[-20:]))
    print(f"\nmean profit first 20 eps: {first:7.1f}")
    print(f"mean profit last  20 eps: {last:7.1f}")
    print("learning signal:", "RISING (good)" if last > first + 200 else "weak/none")
