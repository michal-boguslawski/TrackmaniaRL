"""Tests for the current PPO trainer and actor-critic update path."""

import torch as T

from rl_lib.policy.masks import episode_mask
from rl_lib.tracking.callbacks.base import Callback, CallbackEvent, CallbackList
from rl_lib.tracking.verbosity import Verbosity
from rl_lib.training.ppo.config.trainer import PPOTrainerSettings
from rl_lib.training.ppo.minibatches import get_iid_minibatches
from rl_lib.training.ppo.trainer import PPOTrainer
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


def _settings(*, steps_per_env=4, minibatch_size=2, epochs=1):
    return PPOTrainerSettings(
        rollout={"steps_per_env": steps_per_env, "gamma": 0.9, "gae_lambda": 0.8},
        optimization={"minibatch_size": minibatch_size, "epochs": epochs},
        optimizer={
            "learning_rates": {
                "cnn_lr": 1e-3,
                "sequence_encoder_lr": 1e-3,
                "actor_lr": 1e-3,
                "critic_lr": 1e-3,
            }
        },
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


def test_minibatch_generator_preserves_temporal_windows():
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
