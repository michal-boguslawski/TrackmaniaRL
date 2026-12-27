from pydantic import Field, FiniteFloat, PositiveFloat, PositiveInt

from rl_lib.config_base import StrictModel
from rl_lib.networks.settings.cnn import CNNSettings
from rl_lib.networks.settings.temporal import TemporalConv1dSettings, TemporalSettings


class EncoderConfig(StrictModel):
    """Image and temporal encoder configuration.

    Attributes:
        cnn: Convolutional frame-feature encoder settings.
        temporal: Discriminated union selecting ``conv1d`` or ``gru`` settings.
        stack_size: Number of frames in the temporal input window.
        observation_divisor: Divisor scaling uint8 observations before the offset.
        observation_offset: Offset added after dividing observations.
    """

    cnn: CNNSettings = Field(default_factory=CNNSettings)
    temporal: TemporalSettings = Field(default_factory=TemporalConv1dSettings)
    stack_size: PositiveInt = 4
    observation_divisor: PositiveFloat = Field(default=127.5, gt=0)
    observation_offset: FiniteFloat = -1.0
