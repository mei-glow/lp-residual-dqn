"""
base_stock.py
=============
SOURCE: Self-written.
Classical order-up-to (base-stock) policy with per-regime tuning.

Policy: keep the inventory POSITION (on-hand + in-transit) at a fixed target S.
Order the gap, clipped to [0, Q_max]. Ordering against the position (not just
on-hand) correctly accounts for goods already on the way, which is what makes
base-stock optimal under stationary demand even with lead time
(Clark & Scarf, 1960; Zipkin, 2000).

This module provides:
  - base_stock_order(...)        the raw ordering rule (kept for back-compat)
  - BaseStockPolicy(S)           a policy object with .act(env) -> action_index
  - tune_base_stock(...)         grid-search S per regime
"""

ACTION_MAP = (0, 5, 10, 15, 20, 25, 30)


def _q_to_idx(q, action_map=ACTION_MAP):
    """Snap a raw order quantity to the nearest discrete action index."""
    return min(range(len(action_map)), key=lambda i: abs(action_map[i] - q))


def base_stock_order(inventory_position, S, Q_max=30):
    """Raw rule: order up to target S against the inventory position."""
    return int(max(0, min(round(S - inventory_position), Q_max)))


class BaseStockPolicy:
    """Stateless order-up-to policy. .act(env) reads on-hand + pipeline."""

    name = "base-stock"

    def __init__(self, S, Q_max=30):
        self.S = S
        self.Q_max = Q_max

    def act(self, env):
        pos = env.inventory_position()
        q = base_stock_order(pos, self.S, Q_max=self.Q_max)
        return _q_to_idx(q)

    def __repr__(self):
        return f"BaseStockPolicy(S={self.S})"


def tune_base_stock(regime, seeds, run_episode_fn,
                    S_grid=(15, 20, 25, 30, 40, 50, 60), L=2, **episode_kw):
    """Grid-search S on the given seeds. Returns (best_S, best_mean_profit).

    run_episode_fn(policy, regime, seed, L, **kw) -> total episode profit.
    The same seeds are reused for every S so the search is fair.
    """
    import numpy as np
    best = None
    for S in S_grid:
        pol = BaseStockPolicy(S)
        m = float(np.mean([run_episode_fn(pol, regime, seed=sd, L=L, **episode_kw)
                           for sd in seeds]))
        if best is None or m > best[1]:
            best = (S, m)
    return best
