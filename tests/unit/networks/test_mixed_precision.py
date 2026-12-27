"""Tests for optional CNN-only mixed precision."""

import pytest
import torch as T

from rl_lib.networks.encoder import Encoder
from rl_lib.networks.mixed_precision import resolve_cnn_autocast_dtype


def test_resolve_cnn_autocast_dtype_defaults_to_fp32():
    assert resolve_cnn_autocast_dtype("none", "cpu") is None


def test_bf16_cnn_autocast_requires_cuda():
    with pytest.raises(ValueError, match="CUDA"):
        resolve_cnn_autocast_dtype("bf16", "cpu")


@pytest.mark.skipif(
    not T.cuda.is_available() or not T.cuda.is_bf16_supported(),
    reason="requires CUDA BF16 support",
)
def test_encoder_cnn_features_are_cast_back_to_fp32(encoder_config):
    encoder = (
        Encoder(
            action_dim=3,
            observation_dim=1,
            config=encoder_config,
            cnn_autocast_dtype=T.bfloat16,
        )
        .cuda()
        .eval()
    )
    observations = T.randint(0, 256, (4, 96, 96, 1), dtype=T.uint8, device="cuda")

    with T.no_grad():
        features = encoder.frame_features(observations)

    assert features.dtype == T.float32
    assert T.isfinite(features).all()
