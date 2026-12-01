from pydantic import Field

from rl_lib.config_base import StrictModel


class BaseWrapperSettings(StrictModel):
    """Base class for wrapper settings."""

    name: str = Field(..., description="Name of the wrapper.")
    train_only: bool = Field(
        default=False,
        description="Exclude this wrapper from evaluation environments.",
    )
