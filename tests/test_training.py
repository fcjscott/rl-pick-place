"""M2 harness: config loading and a seconds-long train/eval/log cycle per algorithm."""

import json

import pytest

from rlpp.training import CONFIG_DIR, load_config, smoke_overrides, steps_to_threshold, train


def smoke_cfg(algo, reward):
    cfg = load_config(CONFIG_DIR / "m2" / f"{algo}.yaml", reward, seed=0)
    return load_config(CONFIG_DIR / "m2" / f"{algo}.yaml", reward, seed=0, **smoke_overrides(cfg),
                       experiment="test-smoke")


def test_base_config_is_shared():
    nets = {algo: load_config(CONFIG_DIR / "m2" / f"{algo}.yaml", "dense", 0)["net_arch"]
            for algo in ("sac", "ppo", "dqn")}
    assert len({tuple(n) for n in nets.values()}) == 1, f"network sizes differ: {nets}"


def test_ppo_rejects_her():
    with pytest.raises(ValueError, match="cannot run with reward 'her'"):
        load_config(CONFIG_DIR / "m2" / "ppo.yaml", "her", 0)


def test_steps_to_threshold():
    rows = [{"env_steps": 100, "success_rate": 0.5}, {"env_steps": 200, "success_rate": 0.9}]
    assert steps_to_threshold(rows) == 200
    assert steps_to_threshold(rows[:1]) is None


@pytest.mark.parametrize("algo,reward", [("sac", "her"), ("ppo", "dense"), ("dqn", "her")])
def test_smoke_train(algo, reward, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    final = train(smoke_cfg(algo, reward), results_dir=tmp_path)
    run_dir = tmp_path / "test-smoke" / f"{algo}-{reward}-s0"
    for name in ("config.yaml", "eval.csv", "model.zip", "final.json"):
        assert (run_dir / name).exists(), f"missing {name}"
    assert 0.0 <= final["success_rate"] <= 1.0
    assert json.loads((run_dir / "final.json").read_text())["env_steps"] >= 300
