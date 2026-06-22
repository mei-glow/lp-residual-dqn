"""
demand_generators.py
====================
SOURCE: Self-written.
ADAPTED FROM: the demand-pattern, which follows
  - Poisson / sinusoidal demand conventions in Zipkin (2000), Porteus (1990)
  - shock model after Schmitt & Singh (2012)
  - OR-Gym's pattern of sampling demand inside the env step
    (https://github.com/hubbs5/or-gym -> _generate_demand)
NOT copied from any library. Pure NumPy.

Each generator takes the current timestep `t` and a numpy RandomState `rng`
(so seeding is reproducible and isolated per environment instance) and returns
a single non-negative integer demand value for that step.
"""

import numpy as np


def stable(t, rng, lam=10):
    """Regime 1 - stationary Poisson demand."""
    return int(rng.poisson(lam))


def seasonal(t, rng, base=10, amp=5, period=20, noise_std=1.0):
    """Regime 2 - sinusoidal seasonal demand with Gaussian noise."""
    mean_d = base + amp * np.sin(2 * np.pi * t / period)
    return max(0, int(round(mean_d + rng.normal(0, noise_std))))


def increasing(t, rng, intercept=6, slope=0.15, noise_std=1.0):
    """Regime 3 - linear upward trend with Gaussian noise."""
    mean_d = intercept + slope * t
    return max(0, int(round(mean_d + rng.normal(0, noise_std))))


def shock(t, rng, lam=10, p_shock=0.10, magnitude=15):
    """Regime 4 - Poisson baseline with random additive spikes."""
    d = int(rng.poisson(lam))
    if rng.random() < p_shock:
        d += magnitude
    return d


def seasonal_increasing(t, rng, intercept=6, slope=0.15,
                        amp=5, period=20, noise_std=1.0):
    """Regime 5 - seasonal wave RIDING ON a rising trend.
    A static safety factor cannot simultaneously track the growing mean AND the
    periodic up/down swings, so this stresses exactly the dynamic structure a
    state-dependent residual is meant to exploit.
    """
    mean_d = intercept + slope * t + amp * np.sin(2 * np.pi * t / period)
    return max(0, int(round(mean_d + rng.normal(0, noise_std))))


def seasonal_increasing_shock(t, rng, intercept=6, slope=0.15,
                              amp=5, period=20, noise_std=1.0,
                              p_shock=0.10, magnitude=15):
    """Regime 6 - trend + season + random spikes. The most realistic retail
    pattern (growth, seasonality, flash-sale spikes) and the hardest for any
    single static policy."""
    mean_d = intercept + slope * t + amp * np.sin(2 * np.pi * t / period)
    d = max(0, int(round(mean_d + rng.normal(0, noise_std))))
    if rng.random() < p_shock:
        d += magnitude
    return d


# registry so the env can look up a generator by name
REGIMES = {
    "stable": stable,
    "seasonal": seasonal,
    "increasing": increasing,
    "shock": shock,
    "seasonal_increasing": seasonal_increasing,
    "seasonal_increasing_shock": seasonal_increasing_shock,
}
