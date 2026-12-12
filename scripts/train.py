"""Train one or more runs from a config.

    python scripts/train.py configs/m2/sac.yaml --reward her
    python scripts/train.py configs/m2/sac.yaml --reward her dense --seeds 0 1 2
    python scripts/train.py configs/m2/ppo.yaml --reward dense --smoke   # seconds-long dry run

Each run writes results/runs/<experiment>/<algo>-<reward>-s<seed>/ (CSV logs, model) and,
once exercise E2 is done, an MLflow run. Browse those with:

    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

import argparse

from rlpp.training import load_config, run_name, smoke_overrides, train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--reward", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--timesteps", type=int, help="override total_timesteps")
    parser.add_argument("--smoke", action="store_true", help="tiny budget, to check it runs")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    for reward in args.reward:
        for seed in args.seeds:
            cfg = load_config(args.config, reward, seed)
            if args.smoke:
                cfg = load_config(args.config, reward, seed, **smoke_overrides(cfg),
                                  experiment=f"{cfg['experiment']}-smoke")
            if args.timesteps:
                cfg["total_timesteps"] = args.timesteps
            print(f"== {cfg['experiment']} / {run_name(cfg)}: "
                  f"{cfg['total_timesteps']:,} steps")
            final = train(cfg, use_mlflow=not args.no_mlflow)
            print(f"   success {final['success_rate']:.0%} over "
                  f"{cfg['eval']['final_episodes']} episodes, "
                  f"{final['wall_clock_s']:.0f} s, {final['steps_per_s']:.0f} steps/s")


if __name__ == "__main__":
    main()
