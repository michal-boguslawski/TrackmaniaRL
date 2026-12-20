from typing import Annotated

from pydantic import Field

from rl_lib.envs.settings.wrappers.action_couple import CoupledGasBrakeWrapperSettings
from rl_lib.envs.settings.wrappers.finish_line import FinishLineWrapperSettings
from rl_lib.envs.settings.wrappers.framestack import FrameStackWrapperSettings
from rl_lib.envs.settings.wrappers.grayscale import GrayscaleWrapperSettings
from rl_lib.envs.settings.wrappers.max_and_skip import MaxAndSkipWrapperSettings
from rl_lib.envs.settings.wrappers.off_track_penalty import (
    OffTrackPenaltyWrapperSettings,
)
from rl_lib.envs.settings.wrappers.off_track_termination import (
    OffTrackTerminationWrapperSettings,
)
from rl_lib.envs.settings.wrappers.power_action_penalty import (
    PowerActionPenaltyWrapperSettings,
)
from rl_lib.envs.settings.wrappers.record_episode import (
    RecordEpisodeStatisticsWrapperSettings,
)
from rl_lib.envs.settings.wrappers.record_video import RecordVideoWrapperSettings
from rl_lib.envs.settings.wrappers.reward_on_done import RewardOnDoneWrapperSettings
from rl_lib.envs.settings.wrappers.reward_scale import RewardScaleWrapperSettings

WrapperSettings = Annotated[
    GrayscaleWrapperSettings
    | CoupledGasBrakeWrapperSettings
    | FinishLineWrapperSettings
    | FrameStackWrapperSettings
    | RecordEpisodeStatisticsWrapperSettings
    | RecordVideoWrapperSettings
    | MaxAndSkipWrapperSettings
    | RewardOnDoneWrapperSettings
    | PowerActionPenaltyWrapperSettings
    | RewardScaleWrapperSettings
    | OffTrackPenaltyWrapperSettings
    | OffTrackTerminationWrapperSettings,
    Field(discriminator="name"),
]

__all__ = [
    "CoupledGasBrakeWrapperSettings",
    "FinishLineWrapperSettings",
    "FrameStackWrapperSettings",
    "GrayscaleWrapperSettings",
    "MaxAndSkipWrapperSettings",
    "OffTrackPenaltyWrapperSettings",
    "OffTrackTerminationWrapperSettings",
    "RecordEpisodeStatisticsWrapperSettings",
    "RecordVideoWrapperSettings",
    "RewardOnDoneWrapperSettings",
    "RewardScaleWrapperSettings",
    "WrapperSettings",
]
