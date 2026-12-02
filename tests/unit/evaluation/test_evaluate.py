"""Tests for periodic and final evaluation callback scheduling."""

from threading import Event

from rl_lib.envs.settings.env import EnvironmentSettings
from rl_lib.evaluation.models import EpisodeResult
from rl_lib.tracking.callbacks.base import CallbackEvent
from rl_lib.tracking.callbacks.evaluate import EvaluationCallback
from rl_lib.tracking.config.callbacks.evaluation import EvaluationCallbackSettings
from rl_lib.tracking.sinks.base import MetricsSink


class _CloseableEnv:
    """Minimal closeable stand-in for an evaluation environment."""

    def close(self):
        pass


class _Sink(MetricsSink):
    def __init__(self):
        self.metrics = []
        self.evaluations = []

    def log_metrics(self, metrics, step=None):
        self.metrics.append((dict(metrics), step))

    def log_parameters(self, parameters):
        pass

    def log_config(self, config, artifact_path="config/run_config.yaml"):
        pass

    def log_evaluation(self, results, artifact_path="evaluation/final_results.json"):
        self.evaluations.append((results, artifact_path))

    def log_model(self, model, artifact_path="model", registered_model_name=None):
        pass

    def log_state_dict(self, state_dict, artifact_path="checkpoints"):
        pass

    def log_artifact(self, local_path, artifact_path=None):
        pass


def test_evaluation_callback_triggers_periodic_and_final_evaluations(
    monkeypatch, policy
):
    monkeypatch.setattr(
        "rl_lib.tracking.callbacks.evaluate.make_env",
        lambda config, device: _CloseableEnv(),
    )
    sink = _Sink()
    callback = EvaluationCallback(
        logger=sink,
        config=EvaluationCallbackSettings(interval=2, episodes=2),
        base_env=EnvironmentSettings(),
        run_seed=9,
    )
    calls = []
    results = [EpisodeResult(2.0, 4), EpisodeResult(6.0, 8)]
    monkeypatch.setattr(
        "rl_lib.tracking.callbacks.evaluate.run_inference",
        lambda current_policy, env, **kwargs: calls.append(
            (current_policy, env, kwargs)
        )
        or results,
    )

    callback.on_event(CallbackEvent.ENV_STEP, step=1, policy=policy)
    callback.on_event(CallbackEvent.ENV_STEP, step=2, policy=policy)
    callback.close()

    assert len(calls) == 1
    assert calls[0][2] == {
        "episodes": 2,
        "seed": 9,
        "device": "cpu",
        "deterministic": True,
    }
    assert sink.metrics == [
        (
            {
                "eval/episode/reward": 4.0,
                "eval/episode/length": 6,
                "eval/episode/std": 2.8284271247461903,
            },
            2,
        ),
    ]


def test_final_evaluation_requires_rollout_end_as_configured_event(
    monkeypatch, policy
):
    periodic_started = Event()
    release_periodic = Event()
    calls = []

    monkeypatch.setattr(
        "rl_lib.tracking.callbacks.evaluate.make_env",
        lambda config, device: _CloseableEnv(),
    )

    def run_inference(current_policy, env, **kwargs):
        calls.append(kwargs["deterministic"])
        if len(calls) == 1:
            periodic_started.set()
            assert release_periodic.wait(timeout=2)
        reward = 2.0 if len(calls) == 1 else 6.0
        return [EpisodeResult(reward, 4), EpisodeResult(reward, 4)]

    monkeypatch.setattr(
        "rl_lib.tracking.callbacks.evaluate.run_inference",
        run_inference,
    )
    sink = _Sink()
    callback = EvaluationCallback(
        logger=sink,
        config=EvaluationCallbackSettings(interval=2, episodes=1),
        base_env=EnvironmentSettings(),
    )

    callback.on_event(CallbackEvent.ENV_STEP, step=2, policy=policy)
    assert periodic_started.wait(timeout=2)
    callback.on_event(CallbackEvent.ROLLOUT_END, step=10, policy=policy)
    assert callback._worker.accepted == 1

    release_periodic.set()
    callback.close()

    assert calls == [True]
    assert sink.evaluations == []
    assert sink.metrics == [
        (
            {
                "eval/episode/reward": 2.0,
                "eval/episode/length": 4,
                "eval/episode/std": 0.0,
            },
            2,
        ),
    ]
