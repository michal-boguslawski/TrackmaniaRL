from typing import Generic, TypeVar

from pydantic import Field

from rl_lib.config_base import StrictModel

NameT = TypeVar("NameT", bound=str)


class BaseWrapperSettings(StrictModel, Generic[NameT]):
    """Base class for wrapper settings."""

    name: NameT = Field(..., description="Name of the wrapper.")
    train_only: bool = Field(
        default=False,
        description="Exclude this wrapper from evaluation environments.",
    )
