"""Tests for episode-boundary bootstrap helpers."""

import numpy as np
import pytest
import torch as T

from rl_lib.training.episode_bootstrap import (
    episode_bootstrap_mask,
    final_bootstrap_values,
    stack_final_observations,
)


def test_episode_bootstrap_mask_selects_truncations_and_optional_terminations():
    terminated = T.tensor([True, False, True, False])
    truncated = T.tensor([False, True, True, False])

    T.testing.assert_close(
        episode_bootstrap_mask(terminated, truncated, False),
        T.tensor([False, True, True, False]),
    )
    T.testing.assert_close(
        episode_bootstrap_mask(terminated, truncated, True),
        T.tensor([True, True, True, False]),
    )


def test_stack_final_observations_returns_only_needed_environments():
    observations = np.empty(3, dtype=object)
    observations[0] = np.full((2, 2, 1), 10, dtype=np.uint8)
    observations[1] = None
    observations[2] = np.full((2, 2, 1), 30, dtype=np.uint8)
    info = {
        "final_obs": observations,
        "_final_obs": np.array([True, False, True]),
    }

    stacked = stack_final_observations(
        info,
        T.tensor([True, False, True]),
        device="cpu",
    )

    assert stacked.shape == (2, 2, 2, 1)
    T.testing.assert_close(
        stacked[:, 0, 0, 0],
        T.tensor([10, 30], dtype=T.uint8),
    )


@pytest.mark.parametrize(
    "info",
    [
        {},
        {"final_obs": np.empty(2, dtype=object)},
        {"_final_obs": np.array([True, True])},
    ],
)
def test_stack_final_observations_requires_both_info_fields(info):
    with pytest.raises(RuntimeError, match="final observations"):
        stack_final_observations(info, T.tensor([True, False]), device="cpu")


def test_stack_final_observations_does_not_require_unneeded_final_observations():
    observations = np.empty(2, dtype=object)
    observations[0] = None
    observations[1] = np.full((2, 2, 1), 20, dtype=np.uint8)
    info = {
        "final_obs": observations,
        "_final_obs": np.array([False, True]),
    }

    stacked = stack_final_observations(
        info,
        T.tensor([False, True]),
        device="cpu",
    )

    T.testing.assert_close(
        stacked[:, 0, 0, 0],
        T.tensor([20], dtype=T.uint8),
    )


def test_stack_final_observations_rejects_missing_needed_final_observation():
    observations = np.empty(2, dtype=object)
    observations[0] = np.full((2, 2, 1), 10, dtype=np.uint8)
    observations[1] = None
    info = {
        "final_obs": observations,
        "_final_obs": np.array([True, False]),
    }

    with pytest.raises(RuntimeError, match="final observation"):
        stack_final_observations(
            info,
            T.tensor([False, True]),
            device="cpu",
        )


def test_final_bootstrap_values_scatters_critic_outputs_by_environment():
    current_value = T.full((3,), 99.0)
    mask = T.tensor([True, False, True])
    final_temporal = T.tensor([[2.0, 4.0], [7.0, 1.0]])

    result = final_bootstrap_values(
        final_temporal,
        mask,
        current_value,
        critic=lambda features: features[:, 0],
    )

    T.testing.assert_close(result, T.tensor([2.0, 0.0, 7.0]))


def test_final_bootstrap_values_fast_path_returns_zeros_without_features():
    def unused_critic(features):
        raise AssertionError("critic must not run when no bootstrap is needed")

    result = final_bootstrap_values(
        final_temporal=None,
        bootstrap_mask=T.zeros(2, dtype=T.bool),
        current_value=T.ones(2),
        critic=unused_critic,
    )

    T.testing.assert_close(result, T.zeros(2))


def test_final_bootstrap_values_rejects_missing_features_when_needed():
    with pytest.raises(RuntimeError, match="final-observation features"):
        final_bootstrap_values(
            final_temporal=None,
            bootstrap_mask=T.tensor([True, False]),
            current_value=T.zeros(2),
            critic=lambda features: features[:, 0],
        )


def test_final_bootstrap_values_rejects_feature_count_mismatch():
    with pytest.raises(ValueError, match="feature count"):
        final_bootstrap_values(
            final_temporal=T.zeros(1, 2),
            bootstrap_mask=T.tensor([True, False, True]),
            current_value=T.zeros(3),
            critic=lambda features: features[:, 0],
        )
