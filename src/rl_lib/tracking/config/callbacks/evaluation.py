"""Settings for periodic, final, and diagnostic policy evaluation."""

from typing import Literal

from pydantic import Field, PositiveInt

from rl_lib.config_base import StrictModel
from rl_lib.tracking.callbacks.base import CallbackEvent


class EvaluationCallbackSettings(StrictModel):
    """Configure evaluation cadence, episode counts, and optional diagnostics."""

    name: Literal["evaluation"] = Field(
        default="evaluation",
        description="Callback registry name.",
    )

    interval: PositiveInt = Field(
        default=1,
        gt=0,
        description="Training event interval for periodic evaluation.",
    )
    episodes: PositiveInt = Field(
        default=1,
        gt=0,
        description="Episodes collected during periodic and final evaluation.",
    )
    num_envs: PositiveInt = Field(
        default=1,
        gt=0,
        description="Number of parallel environments used for evaluation.",
    )
    on_event: CallbackEvent = Field(
        default="env_step",
        description="Training callback event that triggers periodic evaluation.",
    )
    stochastic_diagnostic: bool = Field(
        default=False,
        description=(
            "Run one stochastic evaluation at training end, using the same "
            "episode count and seed as the deterministic final evaluation."
        ),
    )
