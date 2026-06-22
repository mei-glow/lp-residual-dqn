"""
lp_oracle.py
============
SOURCE: Self-written formulation; SOLVER is the library call
        scipy.optimize.linprog (HiGHS backend).
        https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html

WHAT THIS IS:
    A receding-horizon (MPC-style) Linear Program that plans W steps of orders
    under a demand forecast, respecting lead time L, then returns ONLY the
    first-step order. It is re-solved every env step with fresh state.
    Formulation: Zipkin (2000) Ch. 3; MPC execution: Garcia et al. (1989).

WHY linprog MINIMIZES so we negate:
    scipy.optimize.linprog solves  min c^T x.  Our goal is to MAXIMIZE profit,
    so the objective vector c stores the NEGATED profit coefficients.

VARIABLE LAYOUT (4*W decision variables, all continuous):
    q_0..q_{W-1}   order placed at each window step          index  0 .. W-1
    s_0..s_{W-1}   units sold (linearizes min(supply,demand)) index  W .. 2W-1
    u_0..u_{W-1}   unmet demand (linearizes the stockout)     index 2W .. 3W-1
    I_0..I_{W-1}   on-hand inventory at END of each step      index 3W .. 4W-1

LEAD TIME ENCODING:
    An order placed at window-step tau becomes available at tau+L.
    For the first L steps the arrivals come from the CURRENT pipeline
    (orders already in transit). For tau >= L the arrival is q_{tau-L}.
    This is the single change that makes the LP differ from a naive
    one-step newsvendor and is what justifies calling it an "LP base policy".
"""

import numpy as np
from scipy.optimize import linprog


class LPOracle:
    def __init__(self, W=12, L=2, p=10, c_o=4, c_h=0.5, c_s=2,
                 Q_max=30, I_max=100):
        assert W > L, "window W must exceed lead time L to plan past the pipeline"
        self.W, self.L = W, L
        self.p, self.c_o, self.c_h, self.c_s = p, c_o, c_h, c_s
        self.Q_max, self.I_max = Q_max, I_max

    def solve(self, I_current, pipeline, d_forecast):
        """
        Args:
            I_current : on-hand inventory now (scalar)
            pipeline  : list of length L; pipeline[k] arrives at window-step k
            d_forecast: list of length W; forecast demand per window step
        Returns:
            q_star : the order to place THIS step, rounded to {0,5,...,30}
        """
        W, L = self.W, self.L
        # index helpers
        q = lambda t: t
        s = lambda t: W + t
        u = lambda t: 2 * W + t
        I = lambda t: 3 * W + t
        n = 4 * W

        # ----- objective (negated profit) -----
        c = np.zeros(n)
        for t in range(W):
            c[q(t)] = self.c_o      # + ordering cost
            c[s(t)] = -self.p       # - revenue  (negated -> appears as -p)
            c[u(t)] = self.c_s      # + stockout penalty
            c[I(t)] = self.c_h      # + holding cost

        A_ub, b_ub = [], []   # inequality rows  A_ub x <= b_ub
        A_eq, b_eq = [], []   # equality rows    A_eq x  = b_eq

        for t in range(W):
            d_hat = d_forecast[t]

            # arrivals a_t: from pipeline if t<L else from the order q_{t-L}
            # (1) supply limit:  s_t <= I_{t-1} + a_t
            #     -> s_t - I_{t-1} - a_t <= 0
            row = np.zeros(n); rhs = 0.0
            row[s(t)] = 1.0
            if t == 0:
                rhs += I_current                 # I_{-1} := I_current (constant)
            else:
                row[I(t - 1)] = -1.0
            if t < L:
                rhs += pipeline[t]               # arrival is a known constant
            else:
                row[q(t - L)] = -1.0             # arrival is a decision variable
            A_ub.append(row); b_ub.append(rhs)

            # (2) demand cap:  s_t <= d_hat
            row = np.zeros(n); row[s(t)] = 1.0
            A_ub.append(row); b_ub.append(d_hat)

            # (3) unmet demand:  u_t >= d_hat - s_t  ->  -u_t - s_t <= -d_hat
            row = np.zeros(n); row[u(t)] = -1.0; row[s(t)] = -1.0
            A_ub.append(row); b_ub.append(-d_hat)

            # (4) inventory balance (equality):
            #     I_t = I_{t-1} + a_t - s_t
            #     -> I_t - I_{t-1} - a_t + s_t = 0
            row = np.zeros(n); rhs = 0.0
            row[I(t)] = 1.0
            row[s(t)] = 1.0
            if t == 0:
                rhs += I_current
            else:
                row[I(t - 1)] = -1.0
            if t < L:
                rhs += pipeline[t]
            else:
                row[q(t - L)] = -1.0
            A_eq.append(row); b_eq.append(rhs)

        # ----- variable bounds -----
        bounds = ([(0, self.Q_max)] * W      # q in [0, Q_max]
                  + [(0, None)] * W          # s >= 0
                  + [(0, None)] * W          # u >= 0
                  + [(0, self.I_max)] * W)   # I in [0, I_max]

        res = linprog(c,
                      A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                      A_eq=np.array(A_eq), b_eq=np.array(b_eq),
                      bounds=bounds, method="highs")

        if res.success:
            q_star = res.x[q(0)]
            # round the continuous LP order onto the discrete action grid
            return min(range(0, self.Q_max + 5, 5), key=lambda a: abs(a - q_star))

        # fallback if the solver ever fails: order against inventory position
        pos = I_current + sum(pipeline)
        target = d_forecast[0] * (L + 1)
        return int(max(0, min(round(target - pos), self.Q_max)))
