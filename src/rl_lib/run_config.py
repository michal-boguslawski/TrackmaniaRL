from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, PositiveInt

from rl_lib.config_base import StrictModel
from rl_lib.envs.settings.env import EnvironmentSettings
from rl_lib.serialization.yaml import YamlModelSerializer
from rl_lib.tracking.config.metrics_logger import TrackingSettings
from rl_lib.training.ppo.config.algorithm import PPOAlgorithmConfig


class RunSettings(StrictModel):
    total_steps: PositiveInt = 3_000_000  # vector-environment steps
    seed: int = Field(default=1, ge=0, le=2**32 - 1)
    device: str = "auto"
    logs_root: str = Field(default="logs")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "DEBUG"
    channels_last: bool = Field(
        default=True,
        description=(
            "Store CNN convolution weights in channels_last (NHWC) memory "
            "format (CUDA only). cuDNN's fastest kernels are NHWC-native; this "
            "removes the per-call NCHW<->NHWC conversion kernels. The permuted "
            "NHWC observations already arrive with channels_last strides."
        ),
    )
    log_config: str | None = None


class CheckpointsCallbackConfig(StrictModel):
    name: Literal["checkpoints"]
    interval: PositiveInt = 200


class RunConfig(StrictModel):
    run: RunSettings = Field(default_factory=RunSettings)
    environment: EnvironmentSettings = Field(default_factory=EnvironmentSettings)
    algorithm: PPOAlgorithmConfig
    tracking: TrackingSettings = Field(default_factory=TrackingSettings)


def load_config(path: str) -> RunConfig:
    """Load and validate a training configuration from YAML."""
    config_path = Path("src") / "rl_lib" / path
    serializer = YamlModelSerializer(RunConfig)
    return serializer.load(config_path)
