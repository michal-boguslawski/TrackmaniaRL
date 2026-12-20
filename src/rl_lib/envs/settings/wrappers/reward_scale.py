from typing import Literal

from pydantic import Field, PositiveFloat

from rl_lib.envs.settings.wrappers.base import BaseWrapperSettings


class RewardScaleWrapperSettings(BaseWrapperSettings[Literal["reward_scale"]]):
    name: Literal["reward_scale"] = Field(
        default="reward_scale", description="Select the scale reward wrapper."
    )
    scaler: PositiveFloat = Field(
        default=1.0,
    )
    train_only: bool = Field(default=True)
