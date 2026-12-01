from typing import Literal

from pydantic import Field, PositiveInt

from rl_lib.envs.settings.wrappers.base import BaseWrapperSettings


class OffTrackTerminationWrapperSettings(BaseWrapperSettings):
    name: Literal["off_track_termination"] = Field(
        default="off_track_termination",
        description="Select the off-track termination wrapper.",
    )
    terminate_after: PositiveInt

    train_only: bool = Field(
        default=True,
        description="Exclude this wrapper from evaluation environments.",
    )
