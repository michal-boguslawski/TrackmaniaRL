"""Tests for the current PPO trainer and actor-critic update path."""

import numpy as np
import pytest
import torch as T

from rl_lib.networks.actor import Actor
from rl_lib.networks.critic import VCritic
from rl_lib.networks.encoder import Encoder
from rl_lib.networks.settings.actor import ActorSettings
from rl_lib.networks.settings.cnn import CNNSettings
from rl_lib.networks.settings.critic import VCriticSettings
from rl_lib.networks.settings.encoder import EncoderConfig
from rl_lib.networks.settings.layer import ConvLayerSettings, LinearLayerSettings
from rl_lib.networks.settings.temporal import TemporalGRUSettings
from rl_lib.policy.masks import episode_mask
from rl_lib.tracking.callbacks.base import Callback, CallbackEvent, CallbackList
from rl_lib.tracking.verbosity import Verbosity
from rl_lib.training.ppo.config.trainer import PPOTrainerSettings
from rl_lib.training.ppo.minibatches import (
    get_iid_minibatches,
    get_sequence_minibatches,
)
from rl_lib.training.ppo.modules import ActorCritic
from rl_lib.training.ppo.trainer import PPOTrainer
from rl_lib.training.ppo.update_loop import run_ppo_update_loop
from rl_lib.training.transitions import Transition

BATCH = 4
STACK_SIZE = 2
ACTION_DIM = 3
OBSERVATION_SHAPE = (96, 96, 1)


class _EventCapture(Callback):
    def __init__(self):
        self.events = []

    def on_event(self, event: CallbackEvent, **kwargs):
        self.events.append((event, kwargs))

    def flush(self):
        pass


def _settings(
    *,
    steps_per_env=4,
    minibatch_size=2,
    epochs=1,
    minibatch_mode="sampled",
    shuffle=True,
    bootstrap_through_termination=False,
    entropy=None,
):
    return PPOTrainerSettings(
        rollout={
            "steps_per_env": steps_per_env,
            "gamma": 0.9,
            "gae_lambda": 0.8,
            "bootstrap_through_termination": bootstrap_through_termination,
        },
        optimization={
            "minibatch_size": minibatch_size,
            "epochs": epochs,
            "minibatch_mode": minibatch_mode,
            "shuffle": shuffle,
        },
        optimizer={
            "learning_rates": {
                "cnn_lr": 1e-3,
                "sequence_encoder_lr": 1e-3,
                "actor_lr": 1e-3,
                "critic_lr": 1e-3,
            }
        },
        loss={"entropy": entropy} if entropy is not None else {},
    )


def _trainer(modules, *, verbosity=Verbosity.ALL, callbacks=None):
    return PPOTrainer(
        modules=modules,
        config=_settings(),
        total_steps=100,
        callbacks=callbacks or CallbackList(),
        verbosity=verbosity,
    )


def _batch(modules):
    observations = T.randint(
        0, 256, (BATCH, STACK_SIZE, *OBSERVATION_SHAPE), dtype=T.uint8
    )
    dones = T.zeros(BATCH, STACK_SIZE, dtype=T.bool)
    distribution, values, action_mean = modules(observations, episode_mask(dones))
    actions = distribution.sample().detach()
    old_log_probs = distribution.log_prob(actions).detach()
    return {
        "observation": observations,
        "action": actions,
        "old_log_probs": old_log_probs,
        "old_values": values.detach(),
        "returns": T.randn(BATCH),
        "advantages": T.randn(BATCH),
        "dones": dones,
    }


def test_minibatch_generator_preserves_temporal_windows(monkeypatch):
    monkeypatch.setattr(
        "rl_lib.training.ppo.minibatches.np.random.permutation",
        lambda indices: indices,
    )
    batch = {
        "observation": T.arange(5).reshape(1, 5, 1, 1, 1).to(T.uint8),
        "dones": T.zeros(1, 5, dtype=T.bool),
        "action": T.zeros(1, 4, ACTION_DIM),
        "old_log_probs": T.zeros(1, 4, ACTION_DIM),
        "critic_value": T.zeros(1, 4),
        "returns": T.zeros(1, 4),
        "advantages": T.zeros(1, 4),
    }

    minibatch = next(get_iid_minibatches(batch, minibatch_size=2, stack_size=2, shuffle=False))

    assert minibatch["observation"].shape == (2, 2, 1, 1, 1)
    assert minibatch["dones"].shape == (2, 2)
    assert minibatch["old_values"].shape == (2,)
    T.testing.assert_close(
        minibatch["observation"][:, :, 0, 0, 0], T.tensor([[0, 1], [1, 2]], dtype=T.uint8)
    )


def test_minibatch_generator_shuffles_transition_indices(monkeypatch):
    monkeypatch.setattr(
        "rl_lib.training.ppo.minibatches.np.random.permutation",
        lambda indices: [4, 0, 5, 1, 3, 2],
    )
    batch = {
        "observation": T.zeros(1, 7, 1, 1, 1, dtype=T.uint8),
        "dones": T.zeros(1, 7, dtype=T.bool),
        "action": T.arange(6).reshape(1, 6, 1),
        "old_log_probs": T.zeros(1, 6, 1),
        "critic_value": T.zeros(1, 6),
        "returns": T.zeros(1, 6),
        "advantages": T.zeros(1, 6),
        "prev_action": T.zeros(1, 6, 1),
    }

    minibatches = list(
        get_iid_minibatches(batch, minibatch_size=2, stack_size=1, shuffle=True)
    )

    T.testing.assert_close(
        T.cat([minibatch["action"][:, 0] for minibatch in minibatches]),
        T.tensor([4, 0, 5, 1, 3, 2]),
    )


def test_minibatch_generator_preserves_transition_order_when_not_shuffled():
    batch = {
        "observation": T.zeros(1, 7, 1, 1, 1, dtype=T.uint8),
        "dones": T.zeros(1, 7, dtype=T.bool),
        "action": T.arange(6).reshape(1, 6, 1),
        "old_log_probs": T.zeros(1, 6, 1),
        "critic_value": T.zeros(1, 6),
        "returns": T.zeros(1, 6),
        "advantages": T.zeros(1, 6),
        "prev_action": T.zeros(1, 6, 1),
    }

    minibatches = list(
        get_iid_minibatches(batch, minibatch_size=2, stack_size=1, shuffle=False)
    )

    T.testing.assert_close(
        T.cat([minibatch["action"][:, 0] for minibatch in minibatches]),
        T.tensor([0, 1, 2, 3, 4, 5]),
    )


def _recurrent_batch():
    time = T.arange(5)
    return {
        "observation": time.reshape(1, 5, 1, 1, 1).to(T.uint8),
        "dones": T.tensor([[False, False, False, True, False]]),
        "action": time.reshape(1, 5, 1).float(),
        "old_log_probs": T.zeros(1, 5, ACTION_DIM),
        "critic_value": T.zeros(1, 5),
        "returns": T.zeros(1, 5),
        "advantages": T.zeros(1, 5),
        "hidden_state": (time + 10).reshape(1, 1, 5, 1).float(),
        "prev_action": time.reshape(1, 5, 1).float(),
    }


def test_sampled_recurrent_minibatches_use_one_frame_and_collected_hidden_state(
    monkeypatch,
):
    monkeypatch.setattr(
        "rl_lib.training.ppo.minibatches.np.random.permutation",
        lambda indices: indices,
    )
    minibatch = next(
        get_iid_minibatches(
            _recurrent_batch(),
            minibatch_size=5,
            stack_size=1,
            shuffle=True,
        )
    )

    assert minibatch["observation"].shape == (5, 1, 1, 1, 1)
    T.testing.assert_close(
        minibatch["observation"][:, :, 0, 0, 0],
        T.tensor([[0], [1], [2], [3], [4]], dtype=T.uint8),
    )
    T.testing.assert_close(
        minibatch["hidden_state"],
        T.tensor([[[10.0], [11.0], [12.0], [13.0], [14.0]]]),
    )
    assert minibatch["prev_action"].shape == (5, 1, 1)
    assert minibatch["dones"] is None


def test_sequence_minibatches_use_fixed_blocks_and_return_done_flags():
    batch = {
        "observation": T.arange(10).reshape(2, 5, 1, 1, 1).to(T.uint8),
        "dones": T.tensor(
            [[False, False, True, False, False], [False, True, False, False, False]]
        ),
        "action": T.arange(10).reshape(2, 5, 1).float(),
        "old_log_probs": T.zeros(2, 5, ACTION_DIM),
        "critic_value": T.zeros(2, 5),
        "returns": T.zeros(2, 5),
        "advantages": T.zeros(2, 5),
        "hidden_state": T.arange(10).reshape(1, 2, 5, 1).float(),
        "prev_action": T.zeros(2, 5, ACTION_DIM),
    }

    minibatches = list(
        get_sequence_minibatches(
            batch,
            minibatch_size=3,
            shuffle=False,
        )
    )

    assert [minibatch["action"].shape[0] for minibatch in minibatches] == [
        3,
        2,
        3,
        2,
    ]
    T.testing.assert_close(
        T.cat([minibatch["action"][:, 0] for minibatch in minibatches]),
        T.arange(10).float(),
    )
    T.testing.assert_close(
        minibatches[0]["hidden_state"],
        T.tensor([[[0.0]]]),
    )
    T.testing.assert_close(
        minibatches[1]["hidden_state"],
        T.tensor([[[3.0]]]),
    )
    T.testing.assert_close(
        T.cat([minibatch["dones"].reshape(-1) for minibatch in minibatches]),
        batch["dones"].reshape(-1),
    )
    assert [minibatch["observation"].shape[:2] for minibatch in minibatches] == [
        (1, 3),
        (1, 2),
        (1, 3),
        (1, 2),
    ]


def test_sequence_blocks_are_limited_by_minibatch_size_not_episode_starts():
    batch = _recurrent_batch()
    minibatches = list(
        get_sequence_minibatches(
            batch,
            minibatch_size=2,
            shuffle=False,
        )
    )

    assert [minibatch["action"].shape[0] for minibatch in minibatches] == [2, 2, 1]
    T.testing.assert_close(
        T.cat([minibatch["action"][:, 0] for minibatch in minibatches]),
        T.arange(5).float(),
    )
    assert [minibatch["observation"].shape[:2] for minibatch in minibatches] == [
        (1, 2),
        (1, 2),
        (1, 1),
    ]
    assert [minibatch["hidden_state"].item() for minibatch in minibatches] == [
        10.0,
        12.0,
        14.0,
    ]
    T.testing.assert_close(
        T.cat([minibatch["dones"].squeeze(0) for minibatch in minibatches]),
        batch["dones"].squeeze(0),
    )


def test_sequence_minibatches_respect_transition_budget():
    settings = _settings(
        steps_per_env=32,
        minibatch_size=32,
        minibatch_mode="sequence",
        shuffle=False,
    )
    transition_count = 31
    num_envs = 16
    batch = {
        "observation": T.zeros(
            num_envs, transition_count, 1, 1, 1, dtype=T.uint8
        ),
        "dones": T.zeros(num_envs, transition_count, dtype=T.bool),
        "action": T.zeros(num_envs, transition_count, 1),
        "old_log_probs": T.zeros(num_envs, transition_count, ACTION_DIM),
        "critic_value": T.zeros(num_envs, transition_count),
        "returns": T.zeros(num_envs, transition_count),
        "advantages": T.zeros(num_envs, transition_count),
        "hidden_state": T.zeros(1, num_envs, transition_count, 1),
        "prev_action": T.zeros(num_envs, transition_count, 1),
    }
    calls = []

    def train_step(**minibatch):
        calls.append(minibatch)
        return {"update/approx_kl": T.tensor(0.0)}

    run_ppo_update_loop(
        batch=batch,
        stack_size=1,
        optimization_settings=settings.optimization,
        training_step=1,
        train_step=train_step,
    )

    assert len(calls) == num_envs
    assert [call["action"].shape[0] for call in calls] == [
        transition_count
    ] * num_envs
    assert all(call["dones"].shape == (1, transition_count) for call in calls)
    assert [call["observation"].shape[:2] for call in calls] == [
        (1, transition_count),
    ] * num_envs
    assert sum(call["action"].shape[0] for call in calls) == num_envs * transition_count


def _recurrent_modules():
    settings = TemporalGRUSettings(out_dim=8, use_prev_action=True)
    encoder = Encoder(
        action_dim=ACTION_DIM,
        observation_dim=1,
        config=EncoderConfig(
            cnn=CNNSettings(
                conv_layers=[
                    ConvLayerSettings(
                        out_channels=4,
                        kernel_size=3,
                        stride=2,
                    )
                ],
                adaptive_pool_size=2,
                hidden_layers=[LinearLayerSettings(out_dim=8)],
                output_settings=LinearLayerSettings(out_dim=8),
            ),
            temporal=settings,
            stack_size=1,
        ),
    )
    actor = Actor(
        action_dim=ACTION_DIM,
        in_dim=encoder.out_dim,
        settings=ActorSettings(
            hidden_layers=[LinearLayerSettings(out_dim=8, activation="gelu")]
        ),
        action_low=np.asarray([-1.0, 0.0, 0.0], dtype=np.float32),
        action_high=np.asarray([1.0, 1.0, 1.0], dtype=np.float32),
    )
    critic = VCritic(
        in_dim=encoder.out_dim,
        settings=VCriticSettings(
            hidden_layers=[LinearLayerSettings(out_dim=8, activation="gelu")]
        ),
    )
    return ActorCritic(encoder=encoder, actor=actor, critic=critic)


def test_sequence_mode_train_step_uses_every_unpadded_recurrent_output():
    modules = _recurrent_modules()
    trainer = PPOTrainer(
        modules=modules,
        config=_settings(
            steps_per_env=5,
            minibatch_size=5,
            minibatch_mode="sequence",
        ),
        total_steps=100,
        callbacks=CallbackList(),
    )

    observations = T.randint(
        0,
        256,
        (1, 5, *OBSERVATION_SHAPE),
        dtype=T.uint8,
    )
    dones = T.tensor([[False, False, True, False, False]])
    hidden_state = T.zeros(1, 1, 8)
    prev_action = T.zeros(1, 5, ACTION_DIM)
    distribution, values, _ = modules(
        observations,
        None,
        hidden_state=hidden_state,
        prev_action=prev_action,
        sequence_mode=True,
        dones=dones,
    )
    action = distribution.sample().detach()
    metrics = trainer.train_step(
        observation=observations,
        action=action,
        old_log_probs=distribution.log_prob(action).detach(),
        old_values=values.detach(),
        returns=T.randn(5),
        advantages=T.randn(5),
        dones=dones,
        hidden_state=hidden_state,
        prev_action=prev_action,
    )

    assert {"total", "policy", "value", "entropy"} <= set(metrics)
    assert all(value.ndim == 0 and T.isfinite(value) for value in metrics.values())


def test_sequence_mode_train_step_requires_done_flags():
    trainer = PPOTrainer(
        modules=_recurrent_modules(),
        config=_settings(
            steps_per_env=2,
            minibatch_size=2,
            minibatch_mode="sequence",
        ),
        total_steps=100,
        callbacks=CallbackList(),
    )

    with pytest.raises(ValueError, match="requires dones"):
        trainer.train_step(
            observation=T.zeros(1, 2, *OBSERVATION_SHAPE, dtype=T.uint8),
            action=T.zeros(2, ACTION_DIM),
            old_log_probs=T.zeros(2, ACTION_DIM),
            old_values=T.zeros(2),
            returns=T.zeros(2),
            advantages=T.zeros(2),
            dones=None,
        )


def test_train_step_returns_finite_losses_and_updates_parameters(modules):
    trainer = _trainer(modules)
    batch = _batch(modules)
    before = [parameter.detach().clone() for parameter in modules.parameters()]

    metrics = trainer.train_step(**batch)

    assert {"total", "policy", "value", "entropy"} <= set(metrics)
    assert all(value.ndim == 0 and T.isfinite(value) for value in metrics.values())
    assert any(
        not T.equal(parameter, old)
        for parameter, old in zip(modules.parameters(), before, strict=True)
    )


def test_core_verbosity_keeps_losses_and_load_bearing_kl(modules):
    trainer = _trainer(modules, verbosity=Verbosity.CORE)

    metrics = trainer.train_step(**_batch(modules))

    assert {"total", "policy", "value", "entropy", "update/approx_kl"} <= set(metrics)
    assert not any(key.startswith("grad_norm/") for key in metrics)


def test_observe_and_maybe_update_run_one_configured_rollout(modules, policy):
    capture = _EventCapture()
    callback_list = CallbackList([capture])
    settings = _settings(steps_per_env=3, minibatch_size=2)
    trainer = PPOTrainer(
        modules=modules,
        config=settings,
        total_steps=100,
        callbacks=callback_list,
    )
    policy.reset()

    updated = False
    for index in range(3):
        observation = T.randint(
            0, 256, (1, *OBSERVATION_SHAPE), dtype=T.uint8
        )
        done = T.zeros(1, dtype=T.bool)
        action, extras = policy.act(observation, done)
        transition = Transition(
            obs=observation,
            action=action,
            reward=T.ones(1),
            terminated=done,
            truncated=done,
            next_obs=observation,
            extras=extras,
            info={},
        )
        trainer.observe(transition)
        updated = trainer.maybe_update(index)

    assert updated
    assert not trainer.rollout_buffer.is_full()
    assert any(event is CallbackEvent.TRAIN_START for event, _ in capture.events)
    assert any(event is CallbackEvent.TRAIN_END for event, _ in capture.events)


def test_entropy_coefficient_decays_once_after_each_complete_update(modules, policy):
    settings = _settings(
        steps_per_env=2,
        minibatch_size=1,
        epochs=3,
        entropy={
            "coefficient": 0.8,
            "decay": 0.5,
            "min_coefficient": 0.01,
        },
    )
    trainer = PPOTrainer(
        modules=modules,
        config=settings,
        total_steps=100,
        callbacks=CallbackList(),
    )
    policy.reset()

    coefficients_used = []
    train_step = trainer.train_step

    def capture_coefficient(**minibatch):
        coefficients_used.append(trainer.losses.entropy_decay.coefficient)
        return train_step(**minibatch)

    trainer.train_step = capture_coefficient

    for rollout in range(2):
        first_step = len(coefficients_used)
        for index in range(2):
            observation = T.randint(
                0, 256, (1, *OBSERVATION_SHAPE), dtype=T.uint8
            )
            done = T.zeros(1, dtype=T.bool)
            action, extras = policy.act(observation, done)
            trainer.observe(
                Transition(
                    obs=observation,
                    action=action,
                    reward=T.ones(1),
                    terminated=done,
                    truncated=done,
                    next_obs=observation,
                    extras=extras,
                    info={},
                )
            )
            updated = trainer.maybe_update(rollout * 2 + index)

        assert updated
        expected_coef = 0.8 * (0.5**rollout)
        used_this_update = coefficients_used[first_step:]
        assert len(used_this_update) >= settings.optimization.epochs
        assert used_this_update == pytest.approx(
            [expected_coef] * len(used_this_update)
        )
        assert trainer.losses.entropy_decay.coefficient == pytest.approx(
            expected_coef * 0.5
        )



def test_observe_stores_final_observation_value_for_terminated_step(modules):
    trainer = PPOTrainer(
        modules=modules,
        config=_settings(bootstrap_through_termination=True),
        total_steps=100,
        callbacks=CallbackList(),
    )
    final_temporal = T.full((1, 8), 2.0)
    transition = Transition(
        obs=T.zeros((1, *OBSERVATION_SHAPE), dtype=T.uint8),
        action=T.zeros(1, ACTION_DIM),
        reward=T.ones(1),
        terminated=T.ones(1, dtype=T.bool),
        truncated=T.zeros(1, dtype=T.bool),
        next_obs=T.zeros((1, *OBSERVATION_SHAPE), dtype=T.uint8),
        extras={
            "temporal": T.zeros(1, 8),
            "log_probs": T.zeros(1, ACTION_DIM),
            "final_temporal": final_temporal,
        },
        info={},
    )

    trainer.observe(transition)

    expected = modules.critic(final_temporal)
    T.testing.assert_close(
        trainer.rollout_buffer._ordered("final_value")[:, 0], expected
    )


def test_observe_requires_final_features_when_termination_bootstrap_is_enabled(
    modules,
):
    trainer = PPOTrainer(
        modules=modules,
        config=_settings(bootstrap_through_termination=True),
        total_steps=100,
        callbacks=CallbackList(),
    )
    transition = Transition(
        obs=T.zeros((1, *OBSERVATION_SHAPE), dtype=T.uint8),
        action=T.zeros(1, ACTION_DIM),
        reward=T.ones(1),
        terminated=T.ones(1, dtype=T.bool),
        truncated=T.zeros(1, dtype=T.bool),
        next_obs=T.zeros((1, *OBSERVATION_SHAPE), dtype=T.uint8),
        extras={
            "temporal": T.zeros(1, 8),
            "log_probs": T.zeros(1, ACTION_DIM),
        },
        info={},
    )

    with pytest.raises(RuntimeError, match="final-observation features"):
        trainer.observe(transition)
