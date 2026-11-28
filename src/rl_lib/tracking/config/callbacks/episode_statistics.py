"""Configuration settings for episode-statistics logging."""

from typing import Literal

from pydantic import Field, PositiveInt

from rl_lib.config_base import StrictModel


class EpisodeStatisticsCallbackSettings(StrictModel):
    """Configure emission timing and aggregation for completed episodes."""

    name: Literal["episode_statistics"] = Field(
        default="episode_statistics",
        description="Callback registry name.",
    )
    mode: Literal["step", "mean"] = Field(
        default="mean",
        description=(
            "Log each completed-step summary immediately, or log episode-weighted "
            "means for a buffer."
        ),
    )
    stats_key: str = Field(
        default="episode",
        min_length=1,
        description="Info-dict key populated by RecordEpisodeStatistics.",
    )
    buffer_length: PositiveInt = Field(
        default=100,
        description=(
            "Mean-mode summaries buffered before automatic logging. Partial "
            "mean buffers can be explicitly flushed; step mode is immediate."
        ),
    )
