"""E2: RunTracker. Run with: pytest tests/exercises/test_e02_tracking.py

Uses a throwaway MLflow store in a temp folder, never the repo's mlflow.db.
"""

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from rlpp import tracking
from rlpp.tracking import REQUIRED_TAGS, RunTracker

CFG = {
    "experiment": "test-exp", "milestone": "M2", "algo": "sac", "reward": "her",
    "env": "reach", "seed": 3, "total_timesteps": 1000,
    "model": {"learning_rate": 0.001, "gamma": 0.95}, "net_arch": [256, 256],
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)            # run files land in tmp_path/mlruns
    tracking.configure(f"sqlite:///{tmp_path / 'mlflow.db'}")
    yield MlflowClient()
    if mlflow.active_run():
        mlflow.end_run()


def finished_run(tmp_path, client):
    artifact = tmp_path / "config.yaml"
    artifact.write_text("algo: sac\n")
    tracker = RunTracker(CFG)
    run_id = tracker.start()
    tracker.log_eval(500, {"success_rate": 0.25, "mean_return": -40.0})
    tracker.log_eval(1000, {"success_rate": 0.75, "mean_return": -20.0})
    tracker.finish({"success_rate": 0.8, "steps_per_s": 123.0}, [artifact])
    return run_id, client.get_run(run_id)


def test_start_returns_run_id(tmp_path, client):
    run_id, run = finished_run(tmp_path, client)
    assert isinstance(run_id, str) and run.info.run_id == run_id


def test_experiment_and_run_name(tmp_path, client):
    _, run = finished_run(tmp_path, client)
    assert client.get_experiment(run.info.experiment_id).name == "test-exp"
    assert run.info.run_name == "sac-her-s3"


def test_tags(tmp_path, client):
    _, run = finished_run(tmp_path, client)
    for tag in REQUIRED_TAGS:
        assert tag in run.data.tags, f"missing tag {tag!r}"
    assert run.data.tags["algo"] == "sac"
    assert run.data.tags["seed"] == "3"
    assert run.data.tags["git_sha"] == tracking.git_sha()


def test_params_are_flattened_config(tmp_path, client):
    _, run = finished_run(tmp_path, client)
    assert run.data.params["model.learning_rate"] == "0.001"
    assert run.data.params["model.gamma"] == "0.95"
    assert run.data.params["total_timesteps"] == "1000"


def test_eval_metrics_have_env_step_axis(tmp_path, client):
    run_id, _ = finished_run(tmp_path, client)
    history = client.get_metric_history(run_id, "eval/success_rate")
    assert [(m.step, m.value) for m in sorted(history, key=lambda m: m.step)] == \
        [(500, 0.25), (1000, 0.75)]


def test_final_metrics_and_artifacts(tmp_path, client):
    run_id, run = finished_run(tmp_path, client)
    assert run.data.metrics["final/success_rate"] == pytest.approx(0.8)
    assert run.data.metrics["final/steps_per_s"] == pytest.approx(123.0)
    assert "config.yaml" in [f.path for f in client.list_artifacts(run_id)]


def test_finish_marks_run_finished(tmp_path, client):
    _, run = finished_run(tmp_path, client)
    assert run.info.status == "FINISHED"


def test_fail_marks_run_failed(tmp_path, client):
    tracker = RunTracker(CFG)
    run_id = tracker.start()
    tracker.fail()
    assert client.get_run(run_id).info.status == "FAILED"
