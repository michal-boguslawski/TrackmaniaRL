"""Temporal encoders for sequences of frame features.

Transforms a ``(batch, seq, feature_dim)`` sequence into per-step features
while preserving the time dimension, using causal left-padded Conv1d layers
(:class:`TemporalCNN1D`) or a GRU (:class:`TemporalGRU`). Recurrent inference
uses a sequence length of one and carries its hidden state between calls.
"""

from dataclasses import dataclass
from logging import getLogger

import torch as T
import torch.nn.functional as F
from torch import nn

from rl_lib.networks.settings.temporal import (
    TemporalConv1dSettings,
    TemporalGRUSettings,
)
from rl_lib.networks.utils import init_layer, make_activation, split_parameter_groups

logger = getLogger(__name__)


@dataclass
class TemporalEncoderOutput:
    """Output of a temporal encoder.

    Attributes:
        features (T.Tensor): Per-step features with shape
            ``(batch, seq, out_dim)``.
        hidden_state (T.Tensor | None): Recurrent hidden state with shape
            ``(num_layers, batch, out_dim)`` for ``TemporalGRU``, or ``None``
            for ``TemporalCNN1D``.
    """

    features: T.Tensor
    hidden_state: T.Tensor | None = None


class TemporalCNN1D(nn.Module):
    """Causal 1D convolution over temporal feature sequences.

    Each Conv1d layer is left-padded by ``dilation * (kernel_size - 1)`` so
    that, with stride 1, the temporal length is preserved at every layer. The
    output at each time step depends only on current and past frames (no
    lookahead).

    Attributes:
        in_dim (int): Input feature dimension per frame.
        cfg (TemporalConv1dSettings): Configuration for the convolution stack.
    """

    def __init__(
        self,
        in_dim: int,
        settings: TemporalConv1dSettings,
        *args,
        **kwargs,
    ):
        """Initialize the causal convolution stack.

        Args:
            in_dim (int): Input feature dimension per frame.
            settings (TemporalConv1dSettings): Convolution stack settings.
            *args: Ignored; accepted for the shared temporal-encoder factory.
            **kwargs: Ignored; accepted for the shared temporal-encoder factory.
        """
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
        """Output feature dimension per time step."""
        return self.cfg.conv_layers[-1].out_channels

    def forward(
        self, x: T.Tensor, mask: T.Tensor | None = None, *args, **kwargs
    ) -> TemporalEncoderOutput:
        """Encode every time step in a feature sequence.

        Args:
            x (T.Tensor): Frame features with shape
                ``(batch, seq, in_dim)``.
            mask (T.Tensor | None): Boolean mask with shape
                ``(batch, seq)`` marking frames to zero out before
                convolution, or ``None`` to keep all frames.
            *args: Ignored; accepted for the shared temporal-encoder interface.
            **kwargs: Ignored; accepted for the shared temporal-encoder interface.

        Returns:
            TemporalEncoderOutput: Per-step features with shape
                ``(batch, seq, out_dim)`` and ``hidden_state=None``.
        """
        if mask is not None:
            # Out-of-place: CNN features may be an activation output needed by autograd.
            x = x.masked_fill(mask.unsqueeze(-1), 0.0)
        x = x.transpose(1, 2)  # (batch, in_dim, seq) for Conv1d
        for left_padding, layer in zip(self._paddings, self._encoder, strict=True):
            if left_padding:
                x = F.pad(x, (left_padding, 0))
            x = layer(x)
        return TemporalEncoderOutput(features=x.transpose(1, 2))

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


class TemporalGRU(nn.Module):
    """Causal GRU over single-frame or temporal feature sequences.

    The GRU does not reset or mask hidden state internally: callers must
    zero ``h`` (and ``prev_action`` when ``use_prev_action`` is enabled) at
    episode boundaries before calling :meth:`forward`.

    Attributes:
        in_dim (int): Input feature dimension per frame.
        action_dim (int): Dimensionality of the previous action, appended to
            frame features when ``cfg.use_prev_action`` is true.
        cfg (TemporalGRUSettings): Configuration for the GRU.
    """

    def __init__(
        self,
        action_dim: int,
        in_dim: int,
        settings: TemporalGRUSettings,
        *args,
        **kwargs,
    ):
        """Initialize the GRU and its optional previous-action input.

        Args:
            action_dim (int): Dimensionality of the previous action.
            in_dim (int): Input feature dimension per frame.
            settings (TemporalGRUSettings): GRU settings, including
                orthogonal weight initialization gain and bias value.
            *args: Ignored; accepted for the shared temporal-encoder factory.
            **kwargs: Ignored; accepted for the shared temporal-encoder factory.
        """
        super().__init__()
        self.in_dim = in_dim
        self.cfg = settings
        self.action_dim = action_dim

        self._gru = nn.GRU(
            input_size=in_dim + (action_dim if self.use_prev_action else 0),
            hidden_size=settings.out_dim,
            num_layers=settings.num_layers,
            batch_first=True,
            dropout=settings.dropout if settings.num_layers > 1 else 0.0,
        )
        init_layer(self._gru, settings.init_gain, settings.init_bias)
        logger.debug("Initialized %s", self)

    @property
    def out_dim(self) -> int:
        """Output feature dimension per time step."""
        return self.cfg.out_dim

    @property
    def use_prev_action(self) -> bool:
        """Whether to concatenate the previous action to the frame features."""
        return self.cfg.use_prev_action

    def forward(
        self,
        x: T.Tensor,
        h: T.Tensor | None = None,
        prev_action: T.Tensor | None = None,
        mask: T.Tensor | None = None,
    ) -> TemporalEncoderOutput:
        """Encode a batch of sequences and return all per-step outputs.

        The caller splits sequences at episode boundaries and initializes ``h``
        appropriately. ``mask`` is accepted for interface compatibility with
        ``TemporalCNN1D`` and is not used by the GRU.

        Args:
            x (T.Tensor): Frame features with shape ``(batch, seq, in_dim)``.
            h (T.Tensor | None): Initial hidden state with shape
                ``(num_layers, batch, out_dim)``, or ``None`` for zero state.
            prev_action (T.Tensor | None): Previous action with shape
                ``(batch, seq, action_dim)``; required when
                ``use_prev_action`` is true.
            mask (T.Tensor | None): Ignored; accepted for the shared
                temporal-encoder interface.

        Returns:
            TemporalEncoderOutput: Per-step features with shape
                ``(batch, seq, out_dim)`` and updated ``hidden_state`` with
                shape ``(num_layers, batch, out_dim)``.

        Raises:
            ValueError: If input or previous-action dimensions do not match the
                configured GRU.
        """
        del mask
        if x.ndim != 3 or x.shape[-1] != self.in_dim:
            raise ValueError(
                f"GRU input must have shape (batch, seq, {self.in_dim}); "
                f"got {tuple(x.shape)}"
            )
        if self.use_prev_action:
            if prev_action is None:
                raise ValueError("prev_action is required when use_prev_action is true")
            if prev_action.ndim != 3 or prev_action.shape[:2] != x.shape[:2]:
                raise ValueError(
                    "prev_action must have shape (batch, seq, action_dim)"
                )
            if prev_action.shape[-1] != self.action_dim:
                raise ValueError(
                    f"prev_action must have action_dim={self.action_dim}; "
                    f"got {prev_action.shape[-1]}"
                )
            x = T.cat([x, prev_action], dim=-1)

        output, h = self._gru(x, h)
        return TemporalEncoderOutput(features=output, hidden_state=h)

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Split parameters into decay and no-decay groups."""
        return split_parameter_groups(self)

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
