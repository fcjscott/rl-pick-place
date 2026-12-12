"""Experiment tracking with MLflow.

Exercise E2 lives here: `RunTracker`, which records one training run. The helpers above it
are prepared for you.

The store is a local SQLite file (`mlflow.db`) plus run files under `mlruns/`, both in the
repo root and not tracked by git. Browse them with:

    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

# MLflow prints a hint about LLM tracing on import; it is irrelevant here.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRACKING_URI = f"sqlite:///{REPO_ROOT / 'mlflow.db'}"

# Tags every run must carry (see "Experiment tracking conventions" in docs/rl-milestones.md).
REQUIRED_TAGS = ("algo", "reward", "env", "seed", "milestone", "git_sha")


def configure(tracking_uri: str | None = None) -> str:
    """Point MLflow at the store: argument, else $MLFLOW_TRACKING_URI, else the repo default."""
    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI
    mlflow.set_tracking_uri(uri)
    return uri


def git_sha() -> str:
    """Commit the code was run from, with a `-dirty` suffix if there were uncommitted changes."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def flatten(cfg: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """{"model": {"gamma": 0.95}} -> {"model.gamma": 0.95}. Lists stay as single values."""
    flat = {}
    for key, value in cfg.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, prefix=f"{name}."))
        else:
            flat[name] = value
    return flat


class RunTracker:
    """EXERCISE E2: record one training run in MLflow.

    `cfg` is the run's full config dict (what `rlpp.training.load_config` returns). It has
    at least: "experiment", "milestone", "algo", "reward", "env", "seed", plus nested
    sections such as "model" and "eval".

    The training loop calls the methods in this order:

        tracker = RunTracker(cfg)
        tracker.start()                              # once, before training
        tracker.log_eval(step, {...})                # after every periodic evaluation
        tracker.finish({...}, [paths])               # once, after the final evaluation
        # or, if training crashed:
        tracker.fail()

    What each method must do:

    start() -> str
        - Use the MLflow experiment named cfg["experiment"] (create it if missing).
        - Start a run named "{algo}-{reward}-s{seed}", e.g. "sac-her-s0".
        - Set every tag in REQUIRED_TAGS. All but "git_sha" come from cfg; use git_sha().
        - Log every config value as a param, using `flatten(cfg)` for the names.
        - Remember and return the run id.

    log_eval(step, metrics)
        - Log each metric as "eval/<name>" at the given step. `step` is the number of
          environment steps so far; it is the x-axis of every curve.

    finish(metrics, artifacts)
        - Log each metric as "final/<name>" (no step needed).
        - Upload each file in `artifacts` (paths to local files) to the run.
        - End the run with status FINISHED.

    fail()
        - End the run with status FAILED, so crashed runs are easy to filter out.

    Hint: the `mlflow` module-level API (set_experiment, start_run, set_tags, log_params,
    log_metric(s), log_artifact, end_run) covers all of this.
    """

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.run_id: str | None = None

    def start(self) -> str:
        # TODO(E2)
        raise NotImplementedError("E2: RunTracker.start")

    def log_eval(self, step: int, metrics: dict[str, float]) -> None:
        # TODO(E2)
        raise NotImplementedError("E2: RunTracker.log_eval")

    def finish(self, metrics: dict[str, float], artifacts: list[str | Path]) -> None:
        # TODO(E2)
        raise NotImplementedError("E2: RunTracker.finish")

    def fail(self) -> None:
        # TODO(E2)
        raise NotImplementedError("E2: RunTracker.fail")


class NullTracker:
    """Stand-in used until E2 is done, so training still runs (CSV logs only)."""

    run_id = None

    def start(self) -> None:
        return None

    def log_eval(self, step: int, metrics: dict[str, float]) -> None:
        pass

    def finish(self, metrics: dict[str, float], artifacts: list[str | Path]) -> None:
        pass

    def fail(self) -> None:
        pass
