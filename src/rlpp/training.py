"""Training harness: config -> env -> SB3 model -> periodic eval -> CSV + MLflow."""

from __future__ import annotations

import copy
import json
import time
import warnings
from pathlib import Path
from typing import Any

import gymnasium as gym
import pandas as pd
import yaml
from stable_baselines3 import DQN, PPO, SAC, HerReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure as configure_logger
from stable_baselines3.common.utils import set_random_seed

from rlpp import tracking
from rlpp.envs import make_env
from rlpp.evaluate import evaluate, sb3_policy
from rlpp.wrappers import DiscreteActions

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
RESULTS_DIR = REPO_ROOT / "results" / "runs"
ALGOS = {"sac": SAC, "ppo": PPO, "dqn": DQN}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path, reward: str, seed: int, **overrides: Any) -> dict[str, Any]:
    """Merge configs/base.yaml with an algorithm config, then pick reward and seed."""
    cfg = _merge(yaml.safe_load((CONFIG_DIR / "base.yaml").read_text()),
                 yaml.safe_load(Path(path).read_text()))
    if reward not in cfg["rewards"]:
        raise ValueError(f"{cfg['algo']} cannot run with reward {reward!r}; "
                         f"allowed: {cfg['rewards']}")
    cfg.update(reward=reward, seed=seed)
    cfg.pop("tune", None)
    return _merge(cfg, overrides)


def smoke_overrides(cfg: dict[str, Any]) -> dict[str, Any]:
    """Tiny budgets so a full train/eval/log cycle finishes in seconds (tests, dry runs)."""
    model = {"ppo": {"n_steps": 64, "batch_size": 32, "n_epochs": 1}}.get(
        cfg["algo"], {"learning_starts": 100, "batch_size": 32, "buffer_size": 2000})
    return {"total_timesteps": 300, "eval": {"freq": 150, "episodes": 2, "final_episodes": 2},
            "model": model}


def run_name(cfg: dict[str, Any]) -> str:
    return f"{cfg['algo']}-{cfg['reward']}-s{cfg['seed']}"


def _env_id(cfg: dict[str, Any]) -> str:
    if cfg["reward"] == "shaped":
        raise NotImplementedError("Shaped reward arrives in M3 (exercise E3).")
    return cfg["env"] + ("_dense" if cfg["reward"] == "dense" else "")


def _wrap(cfg: dict[str, Any]):
    if cfg["algo"] == "dqn":
        return lambda env: DiscreteActions(env, step_size=cfg["discrete_step"])
    return lambda env: env


def make_eval_env(cfg: dict[str, Any]) -> gym.Env:
    return _wrap(cfg)(make_env(_env_id(cfg)))


def build_model(cfg: dict[str, Any]):
    """Create the SB3 model. Every algorithm gets the same network via MultiInputPolicy,
    which flattens the observation dict into one vector before the network."""
    algo = cfg["algo"]
    wrap = _wrap(cfg)
    if algo == "ppo":
        env = make_vec_env(lambda: wrap(make_env(_env_id(cfg))), n_envs=cfg["n_envs"],
                           seed=cfg["seed"])
    else:
        env = wrap(make_env(_env_id(cfg)))
    kwargs = dict(cfg["model"])
    if cfg["reward"] == "her":
        kwargs["replay_buffer_class"] = HerReplayBuffer
        kwargs["replay_buffer_kwargs"] = dict(cfg["her"])
    net_arch = list(cfg["net_arch"])
    return ALGOS[algo]("MultiInputPolicy", env, seed=cfg["seed"], verbose=0,
                       policy_kwargs={"net_arch": net_arch}, **kwargs)


class PeriodicEval(BaseCallback):
    """Evaluate every `eval.freq` env steps; append to eval.csv and the tracker."""

    def __init__(self, cfg: dict[str, Any], out_dir: Path, tracker):
        super().__init__()
        self.cfg, self.out_dir, self.tracker = cfg, out_dir, tracker
        self.eval_env = make_eval_env(cfg)
        self.rows: list[dict[str, float]] = []
        self.next_eval = cfg["eval"]["freq"]
        self.t0 = time.time()

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.cfg["eval"]["freq"]
            self.run_eval()
        return True

    def run_eval(self) -> None:
        result = evaluate(sb3_policy(self.model), self.eval_env,
                          self.cfg["eval"]["episodes"], self.cfg["eval"]["seed"])
        wall = time.time() - self.t0
        row = {"env_steps": self.num_timesteps, "wall_clock_s": wall, **result}
        self.rows.append(row)
        pd.DataFrame(self.rows).to_csv(self.out_dir / "eval.csv", index=False)
        self.tracker.log_eval(self.num_timesteps, {**result, "wall_clock_s": wall})


def _start_tracker(cfg: dict[str, Any], use_mlflow: bool):
    if not use_mlflow:
        return tracking.NullTracker()
    tracking.configure()
    tracker = tracking.RunTracker(cfg)
    try:
        tracker.start()
    except NotImplementedError:
        warnings.warn("E2 (RunTracker) not done yet: logging to CSV only.", stacklevel=2)
        return tracking.NullTracker()
    return tracker


def steps_to_threshold(rows: list[dict[str, float]], threshold: float = 0.8) -> float | None:
    """First evaluated env step with success >= threshold, or None if never reached."""
    return next((r["env_steps"] for r in rows if r["success_rate"] >= threshold), None)


def train(cfg: dict[str, Any], results_dir: Path = RESULTS_DIR, use_mlflow: bool = True,
          folder_suffix: str = "") -> dict[str, Any]:
    """Train one run end to end. Returns the final metrics.

    `folder_suffix` keeps runs that share a name (e.g. tuning values) in separate folders.
    """
    out_dir = Path(results_dir) / cfg["experiment"] / (run_name(cfg) + folder_suffix)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    set_random_seed(cfg["seed"])

    tracker = _start_tracker(cfg, use_mlflow)
    try:
        model = build_model(cfg)
        model.set_logger(configure_logger(str(out_dir), ["csv"]))
        callback = PeriodicEval(cfg, out_dir, tracker)
        start = time.time()
        model.learn(total_timesteps=cfg["total_timesteps"], callback=callback)
        train_time = time.time() - start

        final = evaluate(sb3_policy(model), callback.eval_env,
                         cfg["eval"]["final_episodes"], cfg["eval"]["seed"])
        reached = steps_to_threshold(callback.rows)
        final.update(env_steps=model.num_timesteps, wall_clock_s=train_time,
                     steps_per_s=model.num_timesteps / train_time)
        if reached is not None:
            final["steps_to_80"] = reached

        model.save(out_dir / "model.zip")
        (out_dir / "final.json").write_text(json.dumps(final, indent=2))
        artifacts = [out_dir / name for name in
                     ("config.yaml", "eval.csv", "progress.csv", "final.json", "model.zip")]
        tracker.finish(final, [p for p in artifacts if p.exists()])
    except BaseException:
        try:
            tracker.fail()
        except NotImplementedError:
            pass  # keep the original error visible, not E2's
        raise
    return final
