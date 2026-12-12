"""Equal-budget tuning pass on FetchReach: the same number of tries per algorithm.

    python scripts/tune.py configs/m2/sac.yaml --reward her
    python scripts/tune.py configs/m2/ppo.yaml --reward dense

Runs every value listed under `tune:` in the config (one seed each) into the MLflow
experiment "m2-tuning" (the values are logged as params), then prints a table. Copy the best value into the config.
"""

import argparse
import itertools

import yaml

from rlpp.training import load_config, train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--reward", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, help="override total_timesteps")
    args = parser.parse_args()

    with open(args.config) as f:
        grid = yaml.safe_load(f).get("tune", {})
    names = list(grid)
    results = []
    for values in itertools.product(*grid.values()):
        params = dict(zip(names, values))
        cfg = load_config(args.config, args.reward, args.seed, experiment="m2-tuning",
                          model=params)
        if args.timesteps:
            cfg["total_timesteps"] = args.timesteps
        print(f"== {cfg['algo']} {params}")
        suffix = "".join(f"-{k}={v}" for k, v in params.items())
        final = train(cfg, folder_suffix=suffix)
        results.append((params, final))

    print(f"\n{'params':40s} {'success':>8s} {'steps to 80%':>13s}")
    for params, final in results:
        reached = final.get("steps_to_80")
        print(f"{str(params):40s} {final['success_rate']:8.0%} "
              f"{reached if reached is not None else 'never':>13}")


if __name__ == "__main__":
    main()
