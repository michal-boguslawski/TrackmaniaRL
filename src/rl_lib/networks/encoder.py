"""Image and temporal feature encoder shared by policy inference and PPO training."""

import torch as T
from torch import nn

from rl_lib.networks.cnn import CNN
from rl_lib.networks.settings.encoder import EncoderConfig
from rl_lib.networks.temporal import TemporalCNN1D, TemporalEncoderOutput, TemporalGRU
from rl_lib.networks.utils import flatten_dict


class Encoder(nn.Module):
    """CNN frame encoder followed by a selectable temporal encoder.

    Attributes:
        cfg (EncoderConfig): Image normalization and temporal encoder settings.
        observation_dim (int): Number of channels in raw observations.
        cnn_autocast_dtype (T.dtype | None): Optional autocast dtype for the CNN.
        cnn (CNN): Per-frame convolutional feature extractor.
        sequence_encoder (TemporalCNN1D | TemporalGRU): Temporal aggregator.
    """

    def __init__(
        self,
        action_dim: int,
        observation_dim: int,
        config: EncoderConfig,
        cnn_autocast_dtype: T.dtype | None = None,
    ):
        """Initialize the CNN and the configured temporal encoder.

        Args:
            action_dim (int): Action dimensionality; used by ``TemporalGRU``
                when ``use_prev_action`` is enabled, ignored by ``TemporalCNN1D``.
            observation_dim (int): Number of channels in raw observations.
            config (EncoderConfig): Image and temporal encoder settings.
            cnn_autocast_dtype (T.dtype | None): Optional dtype for CUDA
                autocast around the CNN, with outputs cast back to float32.

        Raises:
            ValueError: If a GRU is configured with ``stack_size != 1``.
        """
        super().__init__()
        if config.temporal.name == "gru" and config.stack_size != 1:
            raise ValueError("GRU encoders require stack_size=1")
        self.cfg = config
        self.observation_dim = observation_dim
        self.cnn_autocast_dtype = cnn_autocast_dtype

        self.cnn = CNN(observation_dim, self.cfg.cnn)

        self.sequence_encoder = (
            TemporalCNN1D if self.cfg.temporal.name == "conv1d" else TemporalGRU
        )(action_dim=action_dim, in_dim=self.cnn.out_dim, settings=self.cfg.temporal)
        self.register_buffer(
            "_divisor", T.tensor(self.cfg.observation_divisor), persistent=False
        )
        self.register_buffer(
            "_offset", T.tensor(self.cfg.observation_offset), persistent=False
        )

    def _normalize(self, frames_nhwc_uint8: T.Tensor) -> T.Tensor:
        x = frames_nhwc_uint8.to(self._divisor.device, T.float32)
        x = T.addcdiv(
            self._offset, x, self._divisor
        )  # same rounding as x / divisor + offset
        return x.permute(0, 3, 1, 2)

    def frame_features(
        self, frames: T.Tensor
    ) -> T.Tensor:  # (N,H,W,C) uint8 -> (N,D), CNN only
        normalized_frames = self._normalize(frames)  # (N,C,H,W)
        autocast_dtype = getattr(self, "cnn_autocast_dtype", None)
        if autocast_dtype is None:
            return self.cnn(normalized_frames).float()
        with T.autocast(device_type="cuda", dtype=autocast_dtype):
            features = self.cnn(normalized_frames)
        return features.float()

    def aggregate(
        self,
        feats: T.Tensor,
        mask: T.Tensor | None = None,
        h: T.Tensor | None = None,
        prev_action: T.Tensor | None = None,
        dones: T.Tensor | None = None,
    ) -> TemporalEncoderOutput:
        """Encode frame features with the configured temporal encoder.

        For ``TemporalGRU``, true values in ``dones`` mark episode-start frames
        where the hidden state resets. ``mask`` is ignored on that path.

        Args:
            feats (T.Tensor): Frame features with shape
                ``(batch, seq, feature)``.
            mask (T.Tensor | None): Boolean mask with shape ``(batch, seq)``
                marking frames to zero out in the conv1d encoder, or ``None``.
            h (T.Tensor | None): Initial recurrent hidden state with shape
                ``(num_layers, batch, out_dim)``, or ``None`` for the conv1d
                encoder.
            prev_action (T.Tensor | None): Previous action with shape
                ``(batch, seq, action_dim)`` when ``use_prev_action`` is
                enabled, or ``None``.
            dones (T.Tensor | None): Boolean episode-start flags with shape
                ``(batch, seq)``; true marks the first frame of a new episode.

        Returns:
            TemporalEncoderOutput: Per-step features with shape
                ``(batch, seq, out_dim)`` and the updated recurrent hidden
                state (or ``None`` for the conv1d encoder).
        """
        return self.sequence_encoder(
            x=feats,
            mask=mask,
            h=h,
            prev_action=prev_action,
            dones=dones,
        )

    def forward(
        self,
        frames: T.Tensor,
        mask: T.Tensor | None = None,
        h: T.Tensor | None = None,
        prev_action: T.Tensor | None = None,
        dones: T.Tensor | None = None,
    ) -> TemporalEncoderOutput:
        """Extract CNN frame features and encode the temporal sequence.

        Args:
            frames (T.Tensor): Raw uint8 observations with shape
                ``(batch, seq, height, width, channel)``.
            mask (T.Tensor | None): Boolean frame mask with shape
                ``(batch, seq)``, applied by the conv1d encoder.
            h (T.Tensor | None): Initial recurrent hidden state with shape
                ``(num_layers, batch, out_dim)``, or ``None``.
            prev_action (T.Tensor | None): Previous action with shape
                ``(batch, seq, action_dim)`` when ``use_prev_action`` is
                enabled, or ``None``.
            dones (T.Tensor | None): Boolean episode-start flags with shape
                ``(batch, seq)``; true marks the first frame of a new episode.

        Returns:
            TemporalEncoderOutput: Per-step features with shape
                ``(batch, seq, out_dim)`` and the updated recurrent hidden
                state (or ``None`` for the conv1d encoder).
        """
        B, T, H, W, C = frames.shape
        frames = frames.view(B * T, H, W, C)
        feats = self.frame_features(frames)  # (B*T,D)
        feats = feats.view(B, T, -1)  # (B,T,D)
        return self.aggregate(
            feats=feats,
            mask=mask,
            h=h,
            prev_action=prev_action,
            dones=dones,
        )

    @property
    def out_dim(self) -> int:
        """Output feature dimension of the temporal encoder."""
        return self.sequence_encoder.out_dim

    @property
    def stack_size(self) -> int:
        """Number of frames in the temporal input window."""
        return self.cfg.stack_size

    def parameter_groups(self) -> dict[str, dict[str, list[nn.Parameter]]]:
        """Return CNN and temporal parameter groups for optimizer setup."""
        return {
            "cnn": self.cnn.parameter_groups(),
            "temporal": self.sequence_encoder.parameter_groups(),
        }

    def config(self) -> dict[str, int | float | str]:
        """Flat, MLflow-loggable hyperparameters for the CNN and temporal encoder."""
        config_dict = {
            "cnn": self.cnn.config(),
            "sequence_encoder": self.sequence_encoder.config(),
        }
        return flatten_dict(config_dict)
