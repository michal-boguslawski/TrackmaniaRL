"""Tests for raw-observation normalization and feature encoding."""

import torch as T

from rl_lib.networks.encoder import Encoder
from rl_lib.networks.settings.cnn import CNNSettings
from rl_lib.networks.settings.encoder import EncoderConfig
from rl_lib.networks.settings.layer import LinearLayerSettings


def test_encoder_normalizes_raw_nhwc_observations(encoder, observations):
    frames = T.stack([observations(1, fill=0)[0], observations(1, fill=255)[0]])

    normalized = encoder._normalize(frames)

    assert normalized.shape == (2, 1, 96, 96)
    assert normalized.dtype is T.float32
    T.testing.assert_close(normalized[0], T.full((1, 96, 96), -1.0))
    T.testing.assert_close(normalized[1], T.full((1, 96, 96), 1.0))


def test_encoder_maps_frames_and_sequences_to_features(encoder, observations):
    frames = observations(3)

    frame_features = encoder.frame_features(frames)
    sequence_output = encoder(
        frames[:2].reshape(1, 2, 96, 96, 1), mask=T.zeros(1, 2, dtype=T.bool)
    )

    assert frame_features.shape == (3, encoder.out_dim)
    assert sequence_output.features.shape == (1, 2, encoder.out_dim)


def test_aggregate_backpropagates_through_masked_relu_features(observations) -> None:
    """Episode masking must not modify CNN activation outputs in-place."""
    config = EncoderConfig(
        cnn=CNNSettings(
            output_settings=LinearLayerSettings(out_dim=16, activation="relu")
        ),
        stack_size=4,
    )
    encoder = Encoder(action_dim=3, observation_dim=1, config=config)
    frames = observations(2).unsqueeze(1).repeat(1, 4, 1, 1, 1)
    mask = T.zeros(2, 4, dtype=T.bool)
    mask[:, -1] = True

    encoder(frames, mask).features.sum().backward()

    gradients = [p.grad for p in encoder.cnn.parameters()]
    assert all(gradient is not None for gradient in gradients)
    assert all(T.isfinite(gradient).all() for gradient in gradients)
    assert any(gradient.abs().sum() > 0 for gradient in gradients)
