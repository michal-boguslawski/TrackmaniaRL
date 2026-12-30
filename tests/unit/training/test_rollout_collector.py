"""Tests for the policy-to-trainer rollout collection boundary."""

import numpy as np
import pytest
import torch as T

from rl_lib.tracking.callbacks.base import Callback, CallbackEvent, CallbackList
from rl_lib.training.rollout_collector import RolloutCollector

NUM_ENVS = 2
OBSERVATION_SHAPE = (96, 96, 1)


class _VectorEnv:
    num_envs = NUM_ENVS
    device = T.device("cpu")

    def __init__(
        self,
        *,
        terminate_at: int | None = None,
        truncate_at: int | None = None,
        provide_final_obs=True,
    ):
        self.step_count = 0
        self.terminate_at = terminate_at
        self.truncate_at = truncate_at
        self.provide_final_obs = provide_final_obs
        self.closed = False

    def reset(self, seed=None):
        self.step_count = 0
        self.seed = seed
        return T.zeros(NUM_ENVS, *OBSERVATION_SHAPE, dtype=T.uint8), {}

    def step(self, action):
        self.step_count += 1
        obs = T.full(
            (NUM_ENVS, *OBSERVATION_SHAPE), self.step_count, dtype=T.uint8
        )
        terminated = T.zeros(NUM_ENVS, dtype=T.bool)
        truncated = T.zeros(NUM_ENVS, dtype=T.bool)
        info = {"step_index": self.step_count}
        if self.terminate_at == self.step_count:
            terminated[0] = True
        if self.truncate_at == self.step_count:
            truncated[1] = True
        episode_ends = terminated | truncated
        if episode_ends.any() and self.provide_final_obs:
            final_obs = np.empty(NUM_ENVS, dtype=object)
            final_obs[:] = None
            for index in episode_ends.nonzero(as_tuple=True)[0].tolist():
                final_obs[index] = np.full(OBSERVATION_SHAPE, 99, dtype=np.uint8)
            info["final_obs"] = final_obs
            info["_final_obs"] = episode_ends.numpy()
        return obs, T.ones(NUM_ENVS), terminated, truncated, info

    def close(self):
        self.closed = True


class _Trainer:
    def __init__(self):
        self.transitions = []
        self.steps = []

    def observe(self, transition):
        self.transitions.append(transition)

    def maybe_update(self, global_step):
        self.steps.append(global_step)
        return False


class _EventRecorder(Callback):
    def __init__(self):
        self.events = []
        self.flushes = 0

    def on_event(self, event: CallbackEvent, **kwargs):
        self.events.append((event, kwargs))

    def flush(self):
        self.flushes += 1


def _collector(
    policy,
    *,
    env=None,
    callbacks=None,
    bootstrap_through_termination=False,
):
    environment = env or _VectorEnv()
    trainer = _Trainer()
    collector = RolloutCollector(
        env=environment,
        policy=policy,
        trainer=trainer,
        callbacks=callbacks,
        seed=17,
        bootstrap_through_termination=bootstrap_through_termination,
    )
    return collector, environment, trainer


def test_run_observes_one_transition_per_vector_step(policy):
    collector, env, trainer = _collector(policy)

    collector.run(training_steps=3)

    assert env.seed == 17
    assert len(trainer.transitions) == 3
    assert trainer.steps == [0, 1, 2]
    for transition in trainer.transitions:
        assert transition.obs.shape == (NUM_ENVS, *OBSERVATION_SHAPE)
        assert transition.action.shape == (NUM_ENVS, 3)
        assert transition.reward.shape == (NUM_ENVS,)
        assert "log_probs" in transition.extras
        assert "temporal" in transition.extras


def test_run_dispatches_rollout_events_and_flushes_at_end(policy):
    recorder = _EventRecorder()
    collector, _, _ = _collector(policy, callbacks=CallbackList([recorder]))

    collector.run(training_steps=2)

    assert [event for event, _ in recorder.events] == [
        CallbackEvent.ENV_STEP,
        CallbackEvent.ENV_STEP,
        CallbackEvent.ROLLOUT_END,
    ]
    assert recorder.events[0][1]["step"] == 0
    assert recorder.events[1][1]["step"] == 1
    assert recorder.flushes == 1


def test_truncation_adds_final_temporal_features_for_bootstrap(policy):
    collector, _, trainer = _collector(policy, env=_VectorEnv(truncate_at=1))

    collector.run(training_steps=1)

    transition = trainer.transitions[0]
    assert transition.truncated.tolist() == [False, True]
    assert transition.extras["final_temporal"].shape == (1, 8)


def test_termination_adds_final_temporal_features_for_bootstrap(policy):
    collector, _, trainer = _collector(
        policy,
        env=_VectorEnv(terminate_at=1),
        bootstrap_through_termination=True,
    )

    collector.run(training_steps=1)

    transition = trainer.transitions[0]
    assert transition.terminated.tolist() == [True, False]
    assert transition.extras["final_temporal"].shape == (1, 8)


def test_missing_final_observation_for_truncation_is_rejected(policy):
    collector, _, _ = _collector(
        policy, env=_VectorEnv(truncate_at=1, provide_final_obs=False)
    )

    with pytest.raises(RuntimeError, match="final observation"):
        collector.run(training_steps=1)


def test_missing_final_observation_for_termination_is_rejected(policy):
    collector, _, _ = _collector(
        policy,
        env=_VectorEnv(terminate_at=1, provide_final_obs=False),
        bootstrap_through_termination=True,
    )

    with pytest.raises(RuntimeError, match="final observation"):
        collector.run(training_steps=1)


def test_unbootstrapped_termination_does_not_require_final_observation(policy):
    collector, _, trainer = _collector(
        policy, env=_VectorEnv(terminate_at=1, provide_final_obs=False)
    )

    collector.run(training_steps=1)

    assert trainer.transitions[0].terminated.tolist() == [True, False]
    assert "final_temporal" not in trainer.transitions[0].extras
