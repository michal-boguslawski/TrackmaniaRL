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
from torch.nn.utils.rnn import (
    PackedSequence,
    pack_sequence,
    pad_packed_sequence,
)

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


@dataclass(frozen=True)
class EpisodeLayout:
    """Metadata for restoring episode-packed outputs to their rollout layout.

    Attributes:
        lengths (list[int]): Length of each packed segment, in packed order.
        last_segment_of_row (list[int]): Last segment index for each batch row.
        batch_size (int): Number of rows in the original sequence batch.
        seq_len (int): Sequence length of each original batch row.
    """

    lengths: list[int]
    last_segment_of_row: list[int]
    batch_size: int
    seq_len: int


def pack_episodes(
    x: T.Tensor,
    dones: T.Tensor,
    h_initial: T.Tensor | None = None,
) -> tuple[PackedSequence, T.Tensor | None, EpisodeLayout]:
    """Pack feature segments split at episode-start flags.

    A true value in ``dones`` marks the first frame of a new episode. Every
    segment starts from a zero hidden state, except the first segment of each
    row, which uses ``h_initial`` unless that row itself starts an episode.

    Args:
        x (T.Tensor): Input features with shape ``(batch, seq, feature)``.
        dones (T.Tensor): Episode-start flags with shape ``(batch, seq)``.
        h_initial (T.Tensor | None): Initial hidden states with shape
            ``(num_layers, batch, hidden_size)``, or ``None`` for zero states.

    Returns:
        tuple[PackedSequence, T.Tensor | None, EpisodeLayout]: Packed feature
        segments, their initial hidden states, and layout metadata for unpacking.

    Raises:
        ValueError: If ``dones`` does not match the batch and sequence shape.
    """
    batch_size, seq_len, _ = x.shape
    if dones.shape != (batch_size, seq_len):
        raise ValueError(
            f"dones must have shape {(batch_size, seq_len)}; "
            f"got {tuple(dones.shape)}"
        )

    segments: list[T.Tensor] = []
    lengths: list[int] = []
    first_segment_of_row: list[int] = []
    last_segment_of_row: list[int] = []
    for row, flags in enumerate(dones.cpu().tolist()):
        first_segment_of_row.append(len(segments))
        row_segments = x[row].tensor_split(
            [t for t in range(1, seq_len) if flags[t]]
        )
        segments.extend(row_segments)
        lengths.extend(segment.shape[0] for segment in row_segments)
        last_segment_of_row.append(len(segments) - 1)

    h0 = None
    if h_initial is not None:
        num_layers, _, hidden_size = h_initial.shape
        h0 = h_initial.new_zeros(num_layers, len(segments), hidden_size)
        h0[:, first_segment_of_row] = h_initial.masked_fill(
            dones[:, 0].view(1, -1, 1),
            0.0,
        )

    layout = EpisodeLayout(
        lengths=lengths,
        last_segment_of_row=last_segment_of_row,
        batch_size=batch_size,
        seq_len=seq_len,
    )
    return pack_sequence(segments, enforce_sorted=False), h0, layout


def unpack_sequence(
    output: PackedSequence,
    h_n: T.Tensor,
    layout: EpisodeLayout,
) -> tuple[T.Tensor, T.Tensor]:
    """Restore packed episode outputs to their original batch and time layout.

    Args:
        output (PackedSequence): Packed per-segment GRU output.
        h_n (T.Tensor): Final hidden states for every packed segment, with shape
            ``(num_layers, num_segments, hidden_size)``.
        layout (EpisodeLayout): Metadata returned by :func:`pack_episodes`.

    Returns:
        tuple[T.Tensor, T.Tensor]: Per-frame outputs with shape
        ``(batch, seq, hidden_size)`` and final hidden states for each original
        row with shape ``(num_layers, batch, hidden_size)``.
    """
    padded, _ = pad_packed_sequence(output, batch_first=True)
    valid = T.arange(padded.shape[1], device=padded.device).unsqueeze(
        0
    ) < T.tensor(layout.lengths, device=padded.device).unsqueeze(1)
    features = padded[valid].view(
        layout.batch_size,
        layout.seq_len,
        padded.shape[-1],
    )
    return features, h_n[:, layout.last_segment_of_row]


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

    When episode-start ``dones`` are provided, the GRU packs episode-bounded
    segments into one call and starts each new episode with a fresh hidden
    state. Without ``dones``, it carries ``h`` through the full input sequence;
    recurrent inference uses that path with one frame per call.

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
        dones: T.Tensor | None = None,
    ) -> TemporalEncoderOutput:
        """Encode a batch of sequences and return all per-step outputs.

        If ``dones`` is provided, each true value marks a new episode and resets
        the hidden state before consuming that frame. Otherwise, ``h`` is carried
        through the sequence without internal resets. ``mask`` is accepted for
        interface compatibility with ``TemporalCNN1D`` and is not used here.

        Args:
            x (T.Tensor): Frame features with shape ``(batch, seq, in_dim)``.
            h (T.Tensor | None): Initial hidden state with shape
                ``(num_layers, batch, out_dim)``, or ``None`` for zero state.
            prev_action (T.Tensor | None): Previous action with shape
                ``(batch, seq, action_dim)``; required when
                ``use_prev_action`` is true.
            mask (T.Tensor | None): Ignored; accepted for the shared
                temporal-encoder interface.
            dones (T.Tensor | None): Boolean episode-start flags with shape
                ``(batch, seq)``; true marks the first frame of a new episode.
                When provided, the GRU resets hidden state at those frames.

        Returns:
            TemporalEncoderOutput: Per-step features with shape
                ``(batch, seq, out_dim)`` and updated ``hidden_state`` with
                shape ``(num_layers, batch, out_dim)``.

        Raises:
            ValueError: If input, done, or previous-action dimensions do not
                match the configured GRU.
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

        if dones is None:
            output, h = self._gru(x, h)
        else:
            packed_input, h0, layout = pack_episodes(x, dones, h)
            packed_output, h_n = self._gru(packed_input, h0)
            output, h = unpack_sequence(packed_output, h_n, layout)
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
