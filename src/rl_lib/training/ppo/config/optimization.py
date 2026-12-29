"""Pydantic settings for PPO optimization and minibatch construction."""

from typing import Literal

from pydantic import Field, PositiveInt

from rl_lib.config_base import StrictModel


class PPOOptimizationSettings(StrictModel):
    """Settings controlling PPO minibatch construction and optimization."""

    minibatch_size: PositiveInt = Field(
        description=(
            "Maximum transitions per optimizer minibatch. In sequence mode, "
            "also the maximum contiguous GRU chunk length."
        )
    )
    epochs: PositiveInt = Field(
        description="Number of optimization passes over a collected rollout."
    )
    minibatch_mode: Literal["sampled", "sequence"] = Field(
        default="sampled",
        description="Use independent transition rows or contiguous GRU sequences.",
    )
    shuffle: bool = Field(
        default=True,
        description="Shuffle sampled transitions or sequence chunks per epoch.",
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
