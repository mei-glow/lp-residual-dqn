"""
inventory_env.py
================
SOURCE: Self-written.
ADAPTED FROM (structure only, NOT copied):
  - Gymnasium env API (reset/step signatures, spaces):
    https://gymnasium.farama.org/api/env/
  - OR-Gym InventoryManagement env structure (Hubbs et al., 2020):
    https://github.com/hubbs5/or-gym/blob/master/or_gym/envs/supply_chain/inventory_management.py
    (I read it to learn how demand is sampled inside step() and how state is
     tracked, then wrote our own single-product lost-sales variant)
  - Reward/dynamics follow the lost-sales newsvendor in Zipkin (2000),
    Porteus (1990), and the lead-time setting in Gijsbrechts et al. (2022).

An explicit pipeline (deque) implementing afixed lead time L. An order placed now is 
appended to the pipeline and only becomes available L steps later. The decision variable
is the inventory POSITION (on-hand + pipeline), which is what makes the LP base 
meaningfully different from a naive base-stock under lead time.
"""

import gymnasium as gym
import numpy as np
from collections import deque

from envs.demand_generators import REGIMES


class InventoryEnv(gym.Env):
    """Single-product, lost-sales inventory environment with fixed lead time.

    Observation (7-dim, all normalized to roughly [0,1] except trend ~[-1,1]):
        [ I/I_max, pipeline_sum/(Q_max*L), d_prev/d_max, d_bar/d_max,
          trend/d_max, q_lp/Q_max, t/T ]

    Action (Discrete(7)): index into action_map = [0,5,10,15,20,25,30].
        This is the FULL-order action space used by Standard / Regime-aware DQN
        and by the LP-only / base-stock baselines. The LP-Residual agent uses a
        thin wrapper (agents/lp_residual_agent.py) that maps a residual index to
        a final order; it does NOT modify this env.
    """

    metadata = {"render_modes": []}

    def __init__(self, regime="stable", K=7, L=2, noise_std=1.0,
                 p=10, c_o=4, c_h=0.5, c_s=2,
                 I_max=100, Q_max=30, T=60, d_max=30, I_init=50):
        super().__init__()
        assert regime in REGIMES, f"unknown regime {regime}"
        self.regime = regime
        self.K = K              # moving-average window for forecast
        self.L = L              # lead time (steps until an order arrives)
        self.noise_std = noise_std
        self.p, self.c_o, self.c_h, self.c_s = p, c_o, c_h, c_s
        self.I_max, self.Q_max, self.T = I_max, Q_max, T
        self.d_max = d_max
        self.I_init = I_init

        self.action_map = [0, 5, 10, 15, 20, 25, 30]
        self.action_space = gym.spaces.Discrete(len(self.action_map))
        # bounds are nominal; trend can go slightly negative, clipped in practice
        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(7,), dtype=np.float32
        )

    # ------------------------------------------------------------------ #
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # use an isolated RNG so each (seed) gives a reproducible demand stream
        self.rng = np.random.RandomState(seed if seed is not None else 0)
        self.t = 0
        self.I = self.I_init
        # pipeline holds L in-transit orders; pipeline[0] arrives next step
        self.pipeline = deque([0] * self.L, maxlen=self.L) if self.L > 0 else deque()
        self.demand_history = [10] * self.K          # warm-start the MA
        obs = self._get_obs(q_lp=0.0)
        return obs, {}

    # ------------------------------------------------------------------ #
    def step(self, action_idx, q_lp=0.0):
        """Advance one day.

        Order of events (must match the LP and the reward exactly):
          1. order q is placed (cost charged now)
          2. the front of the pipeline ARRIVES and is added to on-hand
          3. demand is realized; sales = min(on-hand, demand); rest is lost
          4. holding cost on end-of-day on-hand inventory
        `q_lp` is only passed through into the next observation so the agent
        can see the LP recommendation; it does not affect dynamics.
        """
        q = self.action_map[int(action_idx)]

        # (1)+(2) arrival of the order that was placed L steps ago
        if self.L > 0:
            arrival = self.pipeline.popleft()
            self.pipeline.append(q)               # this order arrives in L steps
        else:
            arrival = q                           # immediate replenishment

        self.I = min(self.I + arrival, self.I_max)

        # (3) demand and fulfillment (lost sales: no backlog)
        d = REGIMES[self.regime](self.t, self.rng, noise_std=self.noise_std) \
            if self.regime in ("seasonal", "increasing",
                               "seasonal_increasing", "seasonal_increasing_shock") \
            else REGIMES[self.regime](self.t, self.rng)
        sold = min(self.I, d)
        unmet = max(0, d - self.I)
        self.I = self.I - sold

        # (4) reward — identical coefficients to the LP objective (Sec 6.2)
        reward = (self.p * sold
                  - self.c_o * q
                  - self.c_h * self.I
                  - self.c_s * unmet)

        # bookkeeping
        self.demand_history.pop(0)
        self.demand_history.append(d)
        self.t += 1
        terminated = self.t >= self.T
        truncated = False

        info = {"demand": d, "sold": sold, "unmet": unmet,
                "inventory": self.I, "pipeline": list(self.pipeline),
                "order": q}
        obs = self._get_obs(q_lp=q_lp)
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------ #
    def _get_obs(self, q_lp):
        d_bar = float(np.mean(self.demand_history[-self.K:]))
        trend = (float(np.mean(self.demand_history[-3:]))
                 - float(np.mean(self.demand_history[:4])))
        d_prev = self.demand_history[-1]
        pipe = sum(self.pipeline) if self.L > 0 else 0
        pipe_norm = pipe / (self.Q_max * max(self.L, 1))
        return np.array([
            self.I / self.I_max,
            pipe_norm,
            d_prev / self.d_max,
            d_bar / self.d_max,
            trend / self.d_max,
            q_lp / self.Q_max,
            self.t / self.T,
        ], dtype=np.float32)

    # convenience: inventory position used by LP / base-stock
    def inventory_position(self):
        return self.I + (sum(self.pipeline) if self.L > 0 else 0)

    def forecast(self, safety=1.0):
        """Flat moving-average forecast (the LP base policy's information)."""
        return float(np.mean(self.demand_history[-self.K:])) * safety
