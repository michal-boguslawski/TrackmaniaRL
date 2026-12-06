"""Environment wrappers package.

Exports WRAPPERS registry for make_env to instantiate Gymnasium wrappers
from config.
"""

from typing import Any

from rl_lib.envs.wrappers.registry import WRAPPERS_REGISTRY
from rl_lib.envs.settings.wrappers import (
    FinishLineWrapperSettings,
    FrameStackWrapperSettings,
    GrayscaleWrapperSettings,
    MaxAndSkipWrapperSettings,
    OffTrackPenaltyWrapperSettings,
    OffTrackTerminationWrapperSettings,
    PowerActionPenaltyWrapperSettings,
    RecordEpisodeStatisticsWrapperSettings,
    RecordVideoWrapperSettings,
    RewardOnDoneWrapperSettings,
    WrapperSettings,
)


def __getattr__(name: str) -> Any:
    """Load the registry lazily to keep wrapper schemas dependency-light."""
    if name == "WRAPPERS":
        return WRAPPERS_REGISTRY
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "WRAPPERS_REGISTRY",
    "FinishLineWrapperSettings",
    "FrameStackWrapperSettings",
    "GrayscaleWrapperSettings",
    "MaxAndSkipWrapperSettings",
    "OffTrackPenaltyWrapperSettings",
    "OffTrackTerminationWrapperSettings",
    "PowerActionPenaltyWrapperSettings",
    "RecordEpisodeStatisticsWrapperSettings",
    "RecordVideoWrapperSettings",
    "RewardOnDoneWrapperSettings",
    "WrapperSettings",
]
