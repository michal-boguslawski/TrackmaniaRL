"""Tests for typed environment wrapper settings and construction."""

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces
from gymnasium.wrappers import FrameStackObservation, GrayscaleObservation

from rl_lib.envs.settings.wrappers import (
    FrameStackWrapperSettings,
    GrayscaleWrapperSettings,
    RewardOnDoneWrapperSettings,
)
from rl_lib.envs.wrappers.factory import make_wrapper
from rl_lib.envs.wrappers.registry import WRAPPERS_REGISTRY
from rl_lib.envs.wrappers.reward_wrappers import RewardOnEpisodeEndWrapper


class _PixelEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, *, terminated=False, lap_finished=False):
        self.observation_space = spaces.Box(0, 255, (16, 16, 3), dtype=np.uint8)
        self.action_space = spaces.Discrete(2)
        self.terminated = terminated
        self.lap_finished = lap_finished

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros((16, 16, 3), dtype=np.uint8), {}

    def step(self, action):
        return (
            np.ones((16, 16, 3), dtype=np.uint8),
            1.0,
            self.terminated,
            not self.terminated,
            {"lap_finished": self.lap_finished},
        )


def test_registry_exposes_current_wrapper_names():
    assert set(WRAPPERS_REGISTRY) == {
        "grayscale",
        "frame_stack",
        "record_episode_stats",
        "record_video",
        "max_and_skip",
        "reward_on_done",
        "off_track_penalty",
        "action_couple",
    }


def test_factory_builds_grayscale_wrapper_from_typed_settings():
    env = make_wrapper(GrayscaleWrapperSettings(keep_dim=True))(_PixelEnv())

    assert isinstance(env, GrayscaleObservation)
    observation, _ = env.reset()
    assert observation.shape == (16, 16, 1)


def test_reward_wrapper_settings_apply_terminal_adjustments():
    settings = RewardOnDoneWrapperSettings(on_terminated=-2.0, on_win=10.0)
    wrapper = make_wrapper(settings)

    ordinary = wrapper(_PixelEnv(terminated=True))
    winning = wrapper(_PixelEnv(terminated=True, lap_finished=True))

    ordinary.reset()
    winning.reset()
    assert ordinary.step(0)[1] == pytest.approx(-1.0)
    assert winning.step(0)[1] == pytest.approx(11.0)
    assert isinstance(ordinary, RewardOnEpisodeEndWrapper)


def test_wrapper_settings_reject_unregistered_options():
    with pytest.raises(ValueError):
        GrayscaleWrapperSettings.model_validate({"name": "grayscale", "skip": 3})
