"""Temporal encoder: 1D convolution over stacked feature sequences.

Reduces a (batch, stack_size, feature_dim) sequence to (batch, out_dim)
via causal left-padded Conv1d layers, keeping the last time step.
"""

from logging import getLogger

import torch as T
import torch.nn.functional as F
from torch import nn

from rl_lib.networks.settings.temporal import TemporalSettings
from rl_lib.networks.utils import init_layer, make_activation, split_parameter_groups

logger = getLogger(__name__)


class TemporalCNN1D(nn.Module):
    """Causal 1D convolution over temporal feature sequences.

    Each Conv1d layer is left-padded by ``dilation * (kernel_size - 1)`` so
    that, with stride 1, the temporal length is preserved at every layer. The
    last time step is returned, which makes the output depend only on current
    and past frames (no lookahead).

    Attributes:
        in_dim (int): Input feature dimension per frame.
        cfg (TemporalSettings): Configuration for the convolution stack.
    """

    def __init__(self, in_dim: int, settings: TemporalSettings):
        super().__init__()
        self.in_dim = in_dim
        self.cfg = settings

        self._paddings: list[int] = []
        layers: list[nn.Module] = []

        in_channels = in_dim
        for layer_cfg in self.cfg.conv_layers:
            self._paddings.append(layer_cfg.dilation * (layer_cfg.kernel_size - 1))
            conv = nn.Conv1d(
                in_channels,
                **layer_cfg.model_dump(
                    exclude=["activation", "init_gain", "init_bias", "padding"]
                ),
                padding=0,
            )
            layers.append(
                nn.Sequential(
                    init_layer(conv, layer_cfg.init_gain, layer_cfg.init_bias),
                    make_activation(layer_cfg.activation),
                )
            )
            in_channels = layer_cfg.out_channels

        self._encoder = nn.ModuleList(layers)
        logger.debug("Initialized %s", self)

    @property
    def out_dim(self) -> int:
        """Output feature dimension after temporal encoding."""
        return self.cfg.conv_layers[-1].out_channels

    def forward(self, x: T.Tensor) -> T.Tensor:
        """Encode sequence of features to fixed-size vector.

        Args:
            x (T.Tensor): Frame features with shape ``(batch, stack_size, in_dim)``.

        Returns:
            T.Tensor: Encoded features with shape ``(batch, out_dim)``.
        """
        x = x.transpose(1, 2)  # (batch, in_dim, stack_size) for Conv1d
        for left_padding, layer in zip(self._paddings, self._encoder, strict=True):
            if left_padding:
                x = F.pad(x, (left_padding, 0))
            x = layer(x)
        return x[..., -1]

    def __repr__(self) -> str:
        n_params = sum(p.numel() for p in super().parameters())
        cfg_fields = ", ".join(f"{k}={v}" for k, v in self.cfg.model_dump().items())
        return (
            f"{self.__class__.__name__}("
            f"in_dim={self.in_dim}, "
            f"{cfg_fields}, "
            f"params={n_params:,})"
        )

    def config(self) -> dict[str, int | str]:
        """Hyperparameters + param count, suitable for mlflow.log_params (with a prefix)."""
        return {
            "in_dim": self.in_dim,
            **self.cfg.model_dump(),
            "n_params": sum(p.numel() for p in super().parameters()),
        }

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        return split_parameter_groups(self)
