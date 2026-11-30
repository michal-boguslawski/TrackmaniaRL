"""Tests for deterministic and stochastic evaluation diagnostics."""

import torch as T

from rl_lib.envs.settings.env import EnvironmentSettings
from rl_lib.evaluation.inference import run_inference
from rl_lib.evaluation.models import EpisodeResult
from rl_lib.tracking.callbacks.base import CallbackEvent
from rl_lib.tracking.callbacks.evaluate import EvaluationCallback
from rl_lib.tracking.config.callbacks.evaluation import EvaluationCallbackSettings
from rl_lib.tracking.sinks.base import MetricsSink


class _SingleStepEnv:
    """Minimal vector environment that completes one episode per step."""

    num_envs = 1

    def reset(self, seed=None):
        return T.zeros((1, 1)), {}

    def step(self, action):
        return (
            T.zeros((1, 1)),
            T.ones(1),
            T.ones(1, dtype=T.bool),
            T.zeros(1, dtype=T.bool),
            {},
        )


class _RecordingPolicy:
    """Policy test double that records action-selection mode."""

    def __init__(self):
        self.training = True
        self.deterministic_modes: list[bool] = []

    def eval(self):
        self.training = False

    def train(self):
        self.training = True

    def reset(self):
        pass

    def act(self, observation, done, deterministic=False):
        self.deterministic_modes.append(deterministic)
        return T.zeros((1, 1)), {}

    def fork(self):
        return self


class _MetricsLogger(MetricsSink):
    """Capture callback metric and evaluation writes."""

    def __init__(self):
        self.metrics = []
        self.evaluations = []

    def log_metrics(self, metrics, step=None):
        self.metrics.append((metrics, step))

    def log_parameters(self, parameters):
        pass

    def log_config(self, config, artifact_path="config/run_config.yaml"):
        pass

    def log_evaluation(
        self,
        results,
        artifact_path="evaluation/final_results.json",
    ):
        self.evaluations.append((results, artifact_path))

    def log_model(self, model, artifact_path="model", registered_model_name=None):
        pass

    def log_state_dict(self, state_dict, artifact_path="checkpoints"):
        pass

    def log_artifact(self, local_path, artifact_path=None):
        pass


def test_run_inference_allows_stochastic_action_selection():
    policy = _RecordingPolicy()

    run_inference(policy, _SingleStepEnv(), episodes=1)
    run_inference(policy, _SingleStepEnv(), episodes=1, deterministic=False)

    assert policy.deterministic_modes == [True, False]


def test_evaluation_callback_logs_one_off_stochastic_diagnostic(monkeypatch):
    calls = []

    def fake_make_env(config, device):
        return object()

    def fake_run_inference(
        policy,
        env,
        episodes,
        seed,
        device,
        deterministic,
    ):
        calls.append((episodes, seed, deterministic))
        reward = 10.0 if deterministic else 6.0
        return [
            EpisodeResult(reward=reward, length=4),
            EpisodeResult(reward=reward, length=4),
        ]

    monkeypatch.setattr(
        "rl_lib.tracking.callbacks.evaluate.make_env",
        fake_make_env,
    )
    monkeypatch.setattr(
        "rl_lib.tracking.callbacks.evaluate.run_inference",
        fake_run_inference,
    )
    logger = _MetricsLogger()
    callback = EvaluationCallback(
        logger=logger,
        config=EvaluationCallbackSettings(
            episodes=2,
            stochastic_diagnostic=True,
        ),
        base_env=EnvironmentSettings(id="unused", num_envs=1),
        run_seed=17,
    )

    callback.on_event(
        CallbackEvent.ROLLOUT_END,
        step=100,
        policy=_RecordingPolicy(),
    )

    assert calls == [(2, 17, True), (2, 17, False)]
    assert logger.metrics[-1] == (
        {
            "eval/diagnostic/stochastic/episodes": 2,
            "eval/diagnostic/stochastic/length_mean": 4,
            "eval/diagnostic/stochastic/reward_mean": 6.0,
            "eval/diagnostic/stochastic/reward_std": 0.0,
            "eval/diagnostic/stochastic/reward_max": 6.0,
            "eval/diagnostic/stochastic/reward_min": 6.0,
        },
        100,
    )
    assert logger.evaluations[-1][1] == "evaluation/stochastic_diagnostic.json"
