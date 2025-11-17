from __future__ import annotations
import numpy as np
from dataclasses import dataclass


@dataclass
class Discretizer:
    bins_t: int = 8
    t_min: float = 15.0
    t_max: float = 35.0

    def digitize(self, obs: np.ndarray) -> tuple:
        idx = np.clip(((obs - self.t_min) / (self.t_max - self.t_min) * self.bins_t).astype(int),
                      0, self.bins_t - 1)
        return tuple(idx.tolist())


class QLearnerTabular:
    def __init__(
        self,
        n_actions: int,
        n_dims: int,
        disc: Discretizer,
        alpha: float = 0.1,
        gamma: float = 0.99,
        eps_start: float = 0.25,
        eps_end: float = 0.02,
        eps_decay_steps: int = 25000,
        seed: int | None = None,
    ):
        self.n_actions = n_actions
        self.n_dims = n_dims
        self.disc = disc
        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps_start
        self.eps_end = eps_end
        self.eps_decay = (eps_start - eps_end) / max(1, eps_decay_steps)
        self.rng = np.random.default_rng(seed)
        self.Q = {}

    def _row(self, key):
        if key not in self.Q:
            self.Q[key] = np.zeros(self.n_actions, dtype=np.float32)
        return self.Q[key]

    def act(self, obs: np.ndarray) -> tuple[int, tuple]:
        key = self.disc.digitize(obs)
        if self.rng.random() < self.eps:
            return int(self.rng.integers(self.n_actions)), key
        q = self._row(key)
        return int(np.argmax(q)), key

    def learn(self, key: tuple, action: int, reward: float, next_obs: np.ndarray, done: bool):
        q = self._row(key)
        if done:
            target = reward
        else:
            next_key = self.disc.digitize(next_obs)
            next_q = self._row(next_key)
            target = reward + self.gamma * float(np.max(next_q))
        q[action] += self.alpha * (target - q[action])
        if self.eps > self.eps_end:
            self.eps = max(self.eps_end, self.eps - self.eps_decay)
