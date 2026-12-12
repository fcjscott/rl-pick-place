"""Environment wrappers used by the training harness.

Exercise E1 lives here: `DiscreteActions`, which lets DQN (discrete actions only) act in
the Fetch environments (continuous 4-D actions).
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class DiscreteActions(gym.ActionWrapper):
    """EXERCISE E1: expose Fetch's continuous action space as a small discrete one.

    The wrapped env takes `Box(-1, 1, (4,))` actions: `[dx, dy, dz, gripper]`. DQN can only
    choose an integer, so this wrapper turns integer `i` into one fixed 4-D action.

    Required action set (8 actions, in this order):

        0: +x    1: -x    2: +y    3: -y    4: +z    5: -z    6: open    7: close

    - Move actions (0-5) move along one axis by `step_size` (a fraction of the env's maximum
      move, 1.0 = 5 cm target change per step) and leave the gripper command at 0.
      In Fetch a gripper command of 0 means "hold the current finger opening", because
      the finger actuators are position-controlled relative to where the fingers are now.
    - `open` and `close` don't move the arm. They send gripper +1 and -1 respectively.

    After construction:
        self.action_space   is gym.spaces.Discrete(8)
        self.action(i)      returns a float32 array of shape (4,), every entry in [-1, 1]

    Things to think about once it works (they come back in M5):
        - Which continuous actions can no longer be expressed at all?
        - What does choosing `step_size` trade off?
    """

    def __init__(self, env: gym.Env, step_size: float = 1.0):
        super().__init__(env)
        if not 0.0 < step_size <= 1.0:
            raise ValueError(f"step_size must be in (0, 1], got {step_size}")
        self.step_size = step_size
        # TODO(E1): build the table of 8 actions and set self.action_space.
        raise NotImplementedError("E1: DiscreteActions.__init__")

    def action(self, act: int) -> np.ndarray:
        # TODO(E1): return the 4-D continuous action for discrete action `act`.
        raise NotImplementedError("E1: DiscreteActions.action")
