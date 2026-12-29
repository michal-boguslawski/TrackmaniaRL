"""Discriminated settings for temporal feature encoders."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, NonNegativeFloat, PositiveFloat, PositiveInt

from rl_lib.config_base import StrictModel
from rl_lib.networks.settings.layer import ConvLayerSettings


class TemporalConv1dSettings(StrictModel):
    """Temporal encoder (TemporalCNN1D) configuration.

    Attributes:
        name: Discriminator tag selecting the causal Conv1d encoder.
        conv_layers: Stack of 1D convolutional layers.
        normalize_input: Apply LayerNorm to input sequence.
        normalize_output: Apply LayerNorm to output.
        norm_eps: LayerNorm epsilon.
        norm_affine: LayerNorm learnable affine parameters.
    """

    name: Literal["conv1d"] = Field(default="conv1d")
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


class TemporalGRUSettings(StrictModel):
    """Temporal encoder (TemporalGRU) configuration.

    Attributes:
        name: Discriminator tag selecting the GRU encoder.
        out_dim: GRU hidden size and output feature dimension.
        num_layers: Number of GRU layers.
        dropout: Dropout probability between GRU layers (only when
            ``num_layers > 1``).
        use_prev_action: Concatenate the previous action to each frame's
            features before the GRU.
        init_gain: Orthogonal initialization gain for GRU weights.
        init_bias: Constant initialization value for GRU biases.
    """

    name: Literal["gru"] = Field(default="gru")
    out_dim: PositiveInt = 128
    num_layers: PositiveInt = 1
    dropout: NonNegativeFloat = Field(0.0, ge=0, le=1)
    use_prev_action: bool = False
    init_gain: PositiveFloat = Field(
        1.0, description="Orthogonal initialization gain for GRU weights."
    )
    init_bias: FiniteFloat = Field(
        0.0, description="Constant initialization value for GRU biases."
    )


TemporalSettings = Annotated[
    TemporalGRUSettings | TemporalConv1dSettings,
    Field(discriminator="name"),
]
