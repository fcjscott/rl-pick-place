"""Reference solution for E2. Replaces RunTracker in src/rlpp/tracking.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlflow

from rlpp.tracking import flatten, git_sha


class RunTracker:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.run_id: str | None = None

    def start(self) -> str:
        cfg = self.cfg
        mlflow.set_experiment(cfg["experiment"])
        run = mlflow.start_run(run_name=f"{cfg['algo']}-{cfg['reward']}-s{cfg['seed']}")
        mlflow.set_tags({key: str(cfg[key]) for key in
                         ("algo", "reward", "env", "seed", "milestone")} | {"git_sha": git_sha()})
        mlflow.log_params(flatten(cfg))
        self.run_id = run.info.run_id
        return self.run_id

    def log_eval(self, step: int, metrics: dict[str, float]) -> None:
        mlflow.log_metrics({f"eval/{k}": v for k, v in metrics.items()}, step=step)

    def finish(self, metrics: dict[str, float], artifacts: list[str | Path]) -> None:
        mlflow.log_metrics({f"final/{k}": v for k, v in metrics.items()})
        for path in artifacts:
            mlflow.log_artifact(str(path))
        mlflow.end_run(status="FINISHED")

    def fail(self) -> None:
        mlflow.end_run(status="FAILED")
