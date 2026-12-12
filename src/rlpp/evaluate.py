"""Evaluate a policy the same way for every algorithm: fixed seeds, success on the last step."""

from __future__ import annotations

from typing import Callable

import gymnasium as gym
import numpy as np


def evaluate(policy: Callable, env: gym.Env, episodes: int, seed: int) -> dict[str, float]:
    """Roll out `policy(obs) -> action` for `episodes` episodes with seeds seed, seed+1, ...

    Using the same seeds for every run means every algorithm is scored on the same set of
    block and goal positions.
    """
    successes, returns, distances = [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, ep_return = False, 0.0
        while not done:
            obs, reward, terminated, truncated, info = env.step(policy(obs))
            ep_return += float(reward)
            done = terminated or truncated
        successes.append(float(info["is_success"]))
        returns.append(ep_return)
        distances.append(float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])))
    return {
        "success_rate": float(np.mean(successes)),
        "mean_return": float(np.mean(returns)),
        "mean_final_distance": float(np.mean(distances)),
    }


def sb3_policy(model) -> Callable:
    """Wrap a Stable-Baselines3 model as a deterministic `policy(obs) -> action`."""
    return lambda obs: model.predict(obs, deterministic=True)[0]
