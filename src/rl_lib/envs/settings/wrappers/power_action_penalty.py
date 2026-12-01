from typing import Literal

from pydantic import Field

from rl_lib.envs.settings.wrappers.base import BaseWrapperSettings


class PowerActionPenaltyWrapperSettings(BaseWrapperSettings):
    name: Literal["power_action_penalty"] = Field(
        default="power_action_penalty",
        description="Select the power action penalty wrapper.",
    )
    power_penalty: list[float] | float = Field(
        default=0.0, description="Penalty weights"
    )

    train_only: bool = Field(
        default=True,
        description="Exclude this wrapper from evaluation environments.",
    )
