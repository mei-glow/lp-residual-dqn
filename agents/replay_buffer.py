"""
replay_buffer.py
================
SOURCE: Self-written.
ADAPTED FROM (structure): CleanRL's use of a simple replay buffer in its
single-file DQN (Huang et al., 2022) -> github.com/vwxyzjn/cleanrl/blob/master/cleanrl/dqn.py
CleanRL uses stable-baselines3's ReplayBuffer; I write a minimal NumPy one so
the project has no extra dependency and every line is inspectable.

A replay buffer stores past transitions (s, a, r, s', done) and lets the agent
sample random minibatches from them. This breaks the temporal correlation
between consecutive steps, which is what makes DQN training stable
(Mnih et al., 2015).
"""

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity, obs_dim, seed=0):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0          # next write position (circular)
        self.size = 0         # current number of stored transitions
        self.rng = np.random.RandomState(seed)

    def add(self, obs, action, reward, next_obs, done):
        i = self.ptr
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.dones[i] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity   # overwrite oldest when full
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = self.rng.randint(0, self.size, size=batch_size)
        return (self.obs[idx], self.actions[idx], self.rewards[idx],
                self.next_obs[idx], self.dones[idx])

    def __len__(self):
        return self.size
