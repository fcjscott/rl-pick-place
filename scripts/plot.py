"""Plot success rate against env steps and wall-clock time for one experiment.

    python scripts/plot.py m2-fetchreach

Reads results/runs/<experiment>/*/eval.csv, groups runs that differ only by seed, and
draws the mean with a band from the worst to the best seed. Saves
results/<experiment>_success.png.
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rlpp.training import RESULTS_DIR


def load_runs(experiment: str) -> dict[str, list[pd.DataFrame]]:
    groups: dict[str, list[pd.DataFrame]] = {}
    for csv in sorted((RESULTS_DIR / experiment).glob("*/eval.csv")):
        cell = re.sub(r"-s\d+$", "", csv.parent.name)   # sac-her-s1 -> sac-her
        groups.setdefault(cell, []).append(pd.read_csv(csv))
    return groups


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment")
    args = parser.parse_args()

    groups = load_runs(args.experiment)
    if not groups:
        raise SystemExit(f"No eval.csv files under {RESULTS_DIR / args.experiment}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for cell, runs in groups.items():
        n = min(len(r) for r in runs)          # align seeds on the shortest run
        success = np.stack([r["success_rate"].to_numpy()[:n] for r in runs])
        for ax, x_col in zip(axes, ("env_steps", "wall_clock_s")):
            x = np.mean([r[x_col].to_numpy()[:n] for r in runs], axis=0)
            line, = ax.plot(x, success.mean(0), label=f"{cell} ({len(runs)} seeds)")
            ax.fill_between(x, success.min(0), success.max(0), color=line.get_color(),
                            alpha=0.2)
    axes[0].set_xlabel("environment steps")
    axes[1].set_xlabel("wall-clock seconds")
    axes[0].set_ylabel("success rate (eval)")
    for ax in axes:
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(args.experiment)
    fig.tight_layout()
    out = RESULTS_DIR.parent / f"{args.experiment}_success.png"
    fig.savefig(out, dpi=130)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
