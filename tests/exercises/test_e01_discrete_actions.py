"""E1: DiscreteActions wrapper. Run with: pytest tests/exercises/test_e01_discrete_actions.py"""

import gymnasium as gym
import numpy as np
import pytest

from rlpp import make_env
from rlpp.wrappers import DiscreteActions

NAMES = ["+x", "-x", "+y", "-y", "+z", "-z", "open", "close"]
EXPECTED = {  # (axis index or None, sign or None, gripper)
    "+x": (0, +1, 0.0), "-x": (0, -1, 0.0), "+y": (1, +1, 0.0), "-y": (1, -1, 0.0),
    "+z": (2, +1, 0.0), "-z": (2, -1, 0.0), "open": (None, None, 1.0),
    "close": (None, None, -1.0),
}


@pytest.fixture
def env():
    return DiscreteActions(make_env("pick"), step_size=0.5)


def test_action_space_is_discrete_8(env):
    assert isinstance(env.action_space, gym.spaces.Discrete)
    assert env.action_space.n == 8


def test_actions_are_valid_continuous_actions(env):
    for i in range(8):
        a = env.action(i)
        assert isinstance(a, np.ndarray) and a.shape == (4,) and a.dtype == np.float32
        assert np.all(a >= -1.0) and np.all(a <= 1.0), f"action {i} out of range: {a}"


@pytest.mark.parametrize("i,name", list(enumerate(NAMES)))
def test_action_table(env, i, name):
    axis, sign, gripper = EXPECTED[name]
    a = env.action(i)
    expected_xyz = np.zeros(3)
    if axis is not None:
        expected_xyz[axis] = sign * 0.5
    np.testing.assert_allclose(a[:3], expected_xyz, err_msg=f"{name}: arm part")
    assert a[3] == pytest.approx(gripper), f"{name}: gripper part"


def test_step_scales_moves():
    full = DiscreteActions(make_env("pick"), step_size=1.0)
    assert full.action(0)[0] == pytest.approx(1.0)
    assert full.action(7)[3] == pytest.approx(-1.0), "gripper commands don't scale with step_size"


def test_bad_step_is_rejected():
    with pytest.raises(ValueError):
        DiscreteActions(make_env("pick"), step_size=0.0)


def test_runs_in_the_env(env):
    env.reset(seed=0)
    grip_before = env.unwrapped._get_obs()["observation"][0]
    for _ in range(5):
        obs, *_ = env.step(0)              # +x
    assert obs["observation"][0] > grip_before + 0.03, "+x should move the gripper along x"
