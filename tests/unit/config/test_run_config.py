"""Tests for the current run, algorithm, and environment settings models."""

import pytest
from pydantic import TypeAdapter, ValidationError

from rl_lib.envs.settings.env import EnvironmentSettings
from rl_lib.envs.settings.wrappers import (
    FrameStackWrapperSettings,
    GrayscaleWrapperSettings,
    RewardOnDoneWrapperSettings,
    WrapperSettings,
)
from rl_lib.run_config import RunConfig, RunSettings


def _minimal_run_config(**overrides) -> RunConfig:
    data = {
        "algorithm": {
            "name": "ppo",
            "network": {"encoder": {}, "actor": {}, "critic": {}},
            "trainer": {
                "optimization": {"minibatch_size": 4, "epochs": 1},
                "rollout": {"steps_per_env": 8},
            },
        }
    }
    data.update(overrides)
    return RunConfig.model_validate(data)


def test_run_and_environment_settings_use_current_defaults():
    config = _minimal_run_config()

    assert isinstance(config.run, RunSettings)
    assert config.run.total_steps > 0
    assert config.environment.id == "CarRacing-v3"
    assert config.environment.num_envs > 0
    assert config.algorithm.name == "ppo"
    assert config.algorithm.trainer.rollout.steps_per_env == 8


def test_environment_settings_accept_registered_wrapper_variants():
    config = EnvironmentSettings.model_validate(
        {
            "wrappers": [
                {"name": "grayscale", "keep_dim": True},
                {"name": "frame_stack", "stack_size": 3},
                {"name": "reward_on_done", "on_terminated": 0.0},
            ]
        }
    )

    assert isinstance(config.wrappers[0], GrayscaleWrapperSettings)
    assert isinstance(config.wrappers[1], FrameStackWrapperSettings)
    assert isinstance(config.wrappers[2], RewardOnDoneWrapperSettings)
    assert config.wrappers[1].stack_size == 3


def test_wrapper_union_rejects_unknown_names_and_options():
    adapter = TypeAdapter(WrapperSettings)

    with pytest.raises(ValidationError):
        adapter.validate_python({"name": "not_registered"})
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        adapter.validate_python({"name": "grayscale", "unknown_option": 3})


def test_run_config_rejects_unknown_fields():
    with pytest.raises(ValidationError, match="unknown_run_field"):
        RunConfig.model_validate(
            {
                "unknown_run_field": True,
                "algorithm": {
                    "name": "ppo",
                    "network": {"encoder": {}, "actor": {}, "critic": {}},
                    "trainer": {
                        "optimization": {"minibatch_size": 4, "epochs": 1},
                        "rollout": {"steps_per_env": 8},
                    },
                },
            }
        )


def test_environment_settings_validate_ranges():
    with pytest.raises(ValidationError):
        EnvironmentSettings(num_envs=0)
    with pytest.raises(ValidationError):
        EnvironmentSettings(reward_normalization_gamma=1.5)
