from pydantic import (
    Field,
    PositiveInt,
)

from rl_lib.config_base import StrictModel
from rl_lib.networks.settings.layer import ConvLayerSettings, LinearLayerSettings


class CNNSettings(StrictModel):
    """Convolutional encoder configuration.

    Attributes:
        conv_layers: List of Conv2d layer configs.
        adaptive_pool_size: Output size of AdaptiveAvgPool2d (H=W).
        hidden_layers: MLP layers after flattening.
        out_dim: Final output dimension.
        output_init_gain: Gain for final Linear layer weight init.
        output_init_bias: Bias for final Linear layer init.
    """

    conv_layers: list[ConvLayerSettings] = Field(
        default_factory=lambda: [
            ConvLayerSettings(out_channels=32, kernel_size=8, stride=4),
            ConvLayerSettings(out_channels=64, kernel_size=4, stride=2),
            ConvLayerSettings(out_channels=64, kernel_size=3),
            # ConvLayerSettings(out_channels=128, kernel_size=3, stride=2),
        ]
    )
    adaptive_pool_size: PositiveInt = 8
    hidden_layers: list[LinearLayerSettings] = Field(default_factory=list)
    output_settings: LinearLayerSettings = Field(
        default_factory=lambda: LinearLayerSettings(
            out_dim=256, activation="relu", init_gain=2**0.5, init_bias=0
        )
    )
