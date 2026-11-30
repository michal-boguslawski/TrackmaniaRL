"""Tests for raw-observation normalization and feature encoding."""

import torch as T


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
    sequence_features = encoder(
        frames[:2].reshape(1, 2, 96, 96, 1), mask=T.zeros(1, 2, dtype=T.bool)
    )

    assert frame_features.shape == (3, encoder.out_dim)
    assert sequence_features.shape == (1, encoder.out_dim)
