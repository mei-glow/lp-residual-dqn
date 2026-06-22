"""
dqn.py
======
SOURCE: Self-written.
ADAPTED FROM: CleanRL single-file DQN (Huang et al., 2022)
  github.com/vwxyzjn/cleanrl/blob/master/cleanrl/dqn.py
I follow CleanRL's recipe (Q-network, target network, replay, epsilon-greedy,
TD(0) Bellman target with a hard target-network update) but rewrite it as a
small reusable class against the env's .act(env) interface, with hyper-params:
MLP 7->64->64->7, replay 10k, target update every 200 steps, epsilon 1.0->0.05 
over the first 200 episodes (Mnih et al., 2015).

Two ways to use the trained agent as a policy:
  - StandardDQNPolicy  : action = full order  (state has q_lp = 0)
  - the SAME agent is reused for the LP-Residual agent.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agents.replay_buffer import ReplayBuffer


class QNetwork(nn.Module):
    """MLP: obs_dim -> 64 -> 64 -> n_actions (proposal Sec 6.3)."""

    def __init__(self, obs_dim=7, n_actions=7, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    """Tabular-style DQN agent operating on a fixed-dim observation vector.

    The agent is policy-agnostic about how the env maps action indices to
    orders: it just learns Q-values over `n_actions` discrete choices. The
    Standard-DQN and LP-Residual settings differ only in (a) what the state
    contains and (b) how the env interprets the chosen index — handled outside.
    """

    def __init__(self, obs_dim=7, n_actions=7,
                 lr=2.5e-4, gamma=0.99, buffer_size=10_000,
                 batch_size=128, target_update=200,
                 eps_start=1.0, eps_end=0.05, eps_decay_episodes=200,
                 learning_starts=1000, train_freq=1, seed=0,
                 device="cpu"):
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update
        self.eps_start, self.eps_end = eps_start, eps_end
        self.eps_decay_episodes = eps_decay_episodes
        self.learning_starts = learning_starts
        self.train_freq = train_freq
        self.n_actions = n_actions
        self.device = torch.device(device)

        torch.manual_seed(seed)
        self.rng = np.random.RandomState(seed)

        self.q = QNetwork(obs_dim, n_actions).to(self.device)
        self.target = QNetwork(obs_dim, n_actions).to(self.device)
        self.target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size, obs_dim, seed=seed)

        self.global_step = 0

    def epsilon(self, episode):
        """Linear decay over the first eps_decay_episodes episodes."""
        frac = min(1.0, episode / self.eps_decay_episodes)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def select_action(self, obs, eps):
        """Epsilon-greedy over Q-values."""
        if self.rng.random() < eps:
            return int(self.rng.randint(self.n_actions))
        with torch.no_grad():
            t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.q(t).argmax(dim=1).item())

    def greedy_action(self, obs):
        """Pure exploitation, for evaluation."""
        with torch.no_grad():
            t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.q(t).argmax(dim=1).item())

    def store(self, obs, action, reward, next_obs, done):
        self.buffer.add(obs, action, reward, next_obs, done)

    def train_step(self):
        """One gradient step on a sampled minibatch (TD(0) Bellman target)."""
        if len(self.buffer) < max(self.batch_size, self.learning_starts):
            return None
        obs, act, rew, nxt, done = self.buffer.sample(self.batch_size)
        obs = torch.as_tensor(obs, device=self.device)
        act = torch.as_tensor(act, device=self.device)
        rew = torch.as_tensor(rew, device=self.device)
        nxt = torch.as_tensor(nxt, device=self.device)
        done = torch.as_tensor(done, device=self.device)

        with torch.no_grad():
            target_max = self.target(nxt).max(dim=1).values
            td_target = rew + self.gamma * target_max * (1.0 - done)
        q_val = self.q(obs).gather(1, act.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(q_val, td_target)   # Huber, as in CleanRL/DQN

        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        self.global_step += 1
        if self.global_step % self.target_update == 0:
            self.target.load_state_dict(self.q.state_dict())
        return float(loss.item())
