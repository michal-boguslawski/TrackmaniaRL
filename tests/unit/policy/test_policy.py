"""Tests for the current stateful policy API."""

import torch as T

from rl_lib.networks.encoder import Encoder
from rl_lib.networks.settings.encoder import EncoderConfig
from rl_lib.networks.settings.temporal import TemporalGRUSettings
from rl_lib.policy.masks import episode_mask
from rl_lib.policy.policy import Policy


def test_policy_act_returns_bounded_actions_and_replay_data(policy, observations):
    actions, extras = policy.act(
        observations(2), T.zeros(2, dtype=T.bool), deterministic=True
    )

    assert actions.shape == (2, 3)
    assert extras["log_probs"].shape == (2, 3)
    assert extras["temporal"].shape == (2, 8)
    assert T.isfinite(extras["log_probs"]).all()
    assert (actions[:, 0] >= -1).all() and (actions[:, 0] <= 1).all()
    assert (actions[:, 1:] >= 0).all() and (actions[:, 1:] <= 1).all()
    assert not actions.requires_grad


def test_gru_policy_rollout_uses_single_step_sequences(
    encoder_config: EncoderConfig, actor, observations
):
    gru_config = encoder_config.model_copy(
        update={
            "temporal": TemporalGRUSettings(out_dim=8, use_prev_action=True),
            "stack_size": 1,
        }
    )
    encoder = Encoder(action_dim=3, observation_dim=1, config=gru_config)
    gru_policy = Policy(encoder=encoder, actor=actor)

    actions, extras = gru_policy.act(
        observations(2), T.zeros(2, dtype=T.bool), deterministic=True
    )

    assert actions.shape == (2, 3)
    assert extras["temporal"].shape == (2, 8)
    assert extras["hidden_state"].shape == (1, 2, 8)
    assert extras["prev_action"].shape == (2, 3)


def test_policy_encodes_history_and_applies_episode_masks(policy, observations):
    observations_batch = observations(2)
    first_done = T.zeros(2, dtype=T.bool)
    second_done = T.tensor([True, False])

    policy.encode(observations_batch, first_done)
    _, done_window = policy._history.peek()
    assert done_window.shape == (2, 2)
    assert not episode_mask(done_window).any()

    policy.encode(observations_batch, second_done)
    _, done_window = policy._history.peek()

    assert done_window.shape == (2, 2)
    T.testing.assert_close(
        episode_mask(done_window), T.tensor([[True, False], [False, False]])
    )


def test_encode_successor_uses_a_selected_history_without_advancing_policy(
    policy, observations
):
    policy.encode(observations(2), T.zeros(2, dtype=T.bool))
    before_features, before_dones = policy._history.peek()
    successor = observations(1)

    encoded = policy.encode_successor(successor, T.tensor([1]))
    after_features, after_dones = policy._history.peek()

    assert encoded.features.shape == (1, 2, 8)
    T.testing.assert_close(after_features, before_features)
    T.testing.assert_close(after_dones, before_dones)


def test_policy_fork_deep_copies_modules_and_history(policy, observations):
    policy.encode(observations(2), T.zeros(2, dtype=T.bool))

    fork = policy.fork()

    assert fork._encoder is not policy._encoder
    assert fork._actor is not policy._actor
    for original, copied in zip(
        policy._encoder.parameters(), fork._encoder.parameters(), strict=True
    ):
        T.testing.assert_close(original, copied)
        assert original.data_ptr() != copied.data_ptr()
    assert fork._history is not policy._history
    for original, copied in zip(
        policy._history.feature_window, fork._history.feature_window, strict=True
    ):
        T.testing.assert_close(original, copied)
        assert original.data_ptr() != copied.data_ptr()

    policy.eval()
    assert not policy._encoder.training
    assert fork._encoder.training

def test_policy_train_and_eval_delegate_to_encoder_and_actor(policy):
    policy.eval()
    assert not policy.training
    assert not policy._actor.training

    policy.train()
    assert policy.training
    assert policy._actor.training
