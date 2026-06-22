"""
lp_only.py
==========
SOURCE: Self-written (wraps agents/lp_oracle.py; solver is scipy.linprog).

Two MPC baselines that follow the lead-time LP plan each step with NO learned
correction:

  - LPOnlyPolicy(safety=1.0)   "bare LP": flat moving-average forecast.
                               Verified weak under lead time (loses to a tuned
                               base-stock on every non-stationary regime).

  - SafetyLPPolicy(safety=s)   "safety LP": the SAME LP but the forecast is
                               inflated by a fixed factor s>1 to hedge the
                               lead-time + forecast-lag under-ordering. A strong
                               but STATIC hand-tuned baseline. Because the factor
                               is uniform it cannot localize buffer to seasonal
                               peaks or random shocks — the gap a learned,
                               state-dependent residual is meant to close.

Both share one implementation; SafetyLP is just LPOnly with safety != 1.0,
exposed as a separate name for clarity in result tables.

Reference: Zipkin (2000) Ch. 3; MPC execution Garcia et al. (1989);
forecast inflation as a safety mechanism follows standard practice
(Syntetos et al., 2005).
"""

from agents.lp_oracle import LPOracle

ACTION_MAP = (0, 5, 10, 15, 20, 25, 30)


def _q_to_idx(q, action_map=ACTION_MAP):
    return min(range(len(action_map)), key=lambda i: abs(action_map[i] - q))


class LPOnlyPolicy:
    """Follow the LP plan; safety=1.0 is the bare LP."""

    def __init__(self, W=12, L=2, safety=1.0,
                 p=10, c_o=4, c_h=0.5, c_s=2, Q_max=30, I_max=100):
        self.oracle = LPOracle(W=W, L=L, p=p, c_o=c_o, c_h=c_h, c_s=c_s,
                               Q_max=Q_max, I_max=I_max)
        self.W = W
        self.safety = safety
        self.name = "bare-LP" if safety == 1.0 else f"safety-LP(x{safety})"

    def act(self, env):
        d_bar = env.forecast(safety=self.safety)   # flat MA, optionally inflated
        forecast = [d_bar] * self.W
        q = self.oracle.solve(env.I, list(env.pipeline), forecast)
        return _q_to_idx(q)

    def __repr__(self):
        return f"LPOnlyPolicy(safety={self.safety}, W={self.W})"


class SafetyLPPolicy(LPOnlyPolicy):
    """Alias for an LP-only policy with a >1 safety factor (clearer name)."""

    def __init__(self, safety=1.3, **kw):
        assert safety > 1.0, "SafetyLP expects safety > 1.0; use LPOnlyPolicy for bare LP"
        super().__init__(safety=safety, **kw)


def tune_safety(regime, seeds, run_episode_fn,
                safety_grid=(1.1, 1.2, 1.3, 1.4, 1.5), W=12, L=2, **episode_kw):
    """Grid-search the safety factor. Returns (best_safety, best_mean_profit).

    Same seeds reused across factors for a fair comparison.
    """
    import numpy as np
    best = None
    for s in safety_grid:
        pol = LPOnlyPolicy(W=W, L=L, safety=s)
        m = float(np.mean([run_episode_fn(pol, regime, seed=sd, L=L, **episode_kw)
                           for sd in seeds]))
        if best is None or m > best[1]:
            best = (s, m)
    return best
