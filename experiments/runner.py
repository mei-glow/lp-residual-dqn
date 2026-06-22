"""
runner.py
=========
SOURCE: Self-written.
A single shared episode loop so every policy (baselines now, DQN later) is
evaluated identically and fairly. A "policy" is any object with
    .act(env) -> action_index   in 0..6.

run_episode returns total episode profit; run_episode_metrics also returns
the per-episode metrics used in Sec 12 (stockout rate, average inventory).
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.inventory_env import InventoryEnv


def run_episode(policy, regime, L=2, T=60, seed=0, noise_std=1.0):
    """Run one 60-day episode under `policy`; return total profit (float)."""
    env = InventoryEnv(regime=regime, L=L, T=T, noise_std=noise_std)
    env.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        a_idx = policy.act(env)
        _, r, term, trunc, _ = env.step(a_idx)
        total += r
        done = term or trunc
    return total


def run_episode_metrics(policy, regime, L=2, T=60, seed=0, noise_std=1.0):
    """Run one episode; return a dict of Sec-12 metrics."""
    env = InventoryEnv(regime=regime, L=L, T=T, noise_std=noise_std)
    env.reset(seed=seed)
    total, done = 0.0, False
    stockout_days, inv_sum, steps = 0, 0.0, 0
    while not done:
        a_idx = policy.act(env)
        _, r, term, trunc, info = env.step(a_idx)
        total += r
        stockout_days += 1 if info["unmet"] > 0 else 0
        inv_sum += info["inventory"]
        steps += 1
        done = term or trunc
    return {
        "profit": total,
        "stockout_rate": stockout_days / steps,
        "avg_inventory": inv_sum / steps,
    }
