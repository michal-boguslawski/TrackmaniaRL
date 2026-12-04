from typing import Literal

from pydantic import Field, PositiveInt

from rl_lib.config_base import StrictModel


class PPOOptimizationSettings(StrictModel):
    minibatch_size: PositiveInt
    epochs: PositiveInt
    minibatch_indexing_mode: Literal["iid", "sequential"] = Field(
        default="iid",
        description="Minibatch sample ordering strategy.",
    )
    advantage_epsilon: float = Field(
        default=1e-8,
        gt=0,
        description="Small constant used when normalizing advantages.",
    )
    advantage_normalization_strategy: Literal["batch", "global"] | None = Field(
        default=None,
        description="Normalize advantages per minibatch, globally, or not at all.",
    )
