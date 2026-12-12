"""Measure how fast this machine trains, then estimate run times to set budgets.

    python scripts/throughput.py              # about 1-2 minutes
    python scripts/throughput.py --steps 5000 # longer, more accurate

Prints raw env speed and training speed per algorithm (training is slower: every step also
updates the networks). Use the numbers to fix total_timesteps in configs/ (M2 checkpoint).
"""

import argparse
import time

from rlpp import make_env
from rlpp.training import build_model, load_config

CONFIGS = {"sac": ("configs/m2/sac.yaml", "her"),
           "ppo": ("configs/m2/ppo.yaml", "dense"),
           "dqn": ("configs/m2/dqn.yaml", "her")}


def env_speed(name: str, steps: int) -> float:
    env = make_env(name)
    env.reset(seed=0)
    start = time.time()
    for _ in range(steps):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            env.reset()
    return steps / (time.time() - start)


def train_speed(config: str, reward: str, steps: int) -> float:
    cfg = load_config(config, reward, seed=0)
    if "learning_starts" in cfg["model"]:
        # Start updating after two episodes, so nearly every measured step includes an update.
        cfg["model"]["learning_starts"] = 100
    model = build_model(cfg)
    start = time.time()
    model.learn(total_timesteps=steps)
    return steps / (time.time() - start)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    args = parser.parse_args()

    print("Raw environment speed (random actions, no learning):")
    for name in ("reach", "pick"):
        print(f"  {name:6s} {env_speed(name, args.steps):8.0f} steps/s")

    print("\nTraining speed on FetchReach (env steps per second, including updates):")
    speeds = {}
    for algo, (config, reward) in CONFIGS.items():
        try:
            speeds[algo] = train_speed(config, reward, args.steps)
        except NotImplementedError as err:
            print(f"  {algo:4s} skipped: {err}")
            continue
        print(f"  {algo:4s} ({reward:5s}) {speeds[algo]:8.0f} steps/s")

    print("\nEstimated hours per run (one seed):")
    print(f"  {'algo':4s} {'1M steps':>10s} {'3 seeds x 4 cells':>18s}")
    for algo, speed in speeds.items():
        hours = 1_000_000 / speed / 3600
        print(f"  {algo:4s} {hours:10.1f} {hours * 12:18.1f}")
    print("\nThese are FetchReach numbers. If the raw speeds of reach and pick above are close,\n"
          "they carry over to pick-and-place. Use them to decide budgets before M3.")


if __name__ == "__main__":
    main()
