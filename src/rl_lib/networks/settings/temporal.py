from pydantic import (
    Field,
    PositiveFloat,
)

from rl_lib.config_base import StrictModel
from rl_lib.networks.settings.layer import ConvLayerSettings


class TemporalSettings(StrictModel):
    """Temporal encoder (TemporalCNN1D) configuration.

    Attributes:
        out_dim: Output feature dimension.
        normalize_input: Apply LayerNorm to input sequence.
        normalize_output: Apply LayerNorm to output.
        bias: Include bias in Conv1d.
        norm_eps: LayerNorm epsilon.
        norm_affine: LayerNorm learnable affine parameters.
    """

    conv_layers: list[ConvLayerSettings] = Field(
        default_factory=lambda: [
            ConvLayerSettings(out_channels=128, kernel_size=3),
            ConvLayerSettings(out_channels=128, kernel_size=3),
        ]
    )
    normalize_input: bool = False
    normalize_output: bool = False
    norm_eps: PositiveFloat = 1e-5
    norm_affine: bool = True
