"""Reference solution for E1. Replaces DiscreteActions in src/rlpp/wrappers.py."""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class DiscreteActions(gym.ActionWrapper):
    def __init__(self, env: gym.Env, step_size: float = 1.0):
        super().__init__(env)
        if not 0.0 < step_size <= 1.0:
            raise ValueError(f"step_size must be in (0, 1], got {step_size}")
        self.step_size = step_size
        moves = [(axis, sign) for axis in range(3) for sign in (+1.0, -1.0)]
        table = []
        for axis, sign in moves:
            a = np.zeros(4, dtype=np.float32)
            a[axis] = sign * step_size
            table.append(a)
        table.append(np.array([0, 0, 0, +1], dtype=np.float32))   # open
        table.append(np.array([0, 0, 0, -1], dtype=np.float32))   # close
        self._table = np.stack(table)
        self.action_space = gym.spaces.Discrete(len(table))

    def action(self, act: int) -> np.ndarray:
        return self._table[int(act)].copy()
