from typing import Literal

from pydantic import Field, FiniteFloat

from rl_lib.envs.settings.wrappers.base import BaseWrapperSettings


class FinishLineWrapperSettings(BaseWrapperSettings[Literal["finish_line"]]):

    name: Literal["finish_line"] = Field(
        default="finish_line", description="Select the finish line termination wrapper."
    )
    radius: FiniteFloat = Field(
        default=15,
    )

    extra_steps: int = Field(
        default=0,
    )
    train_only: bool = Field(default=True)
