from types import SimpleNamespace
from typing import Any

import torch as T

from rl_lib.tracking.callbacks.base import CallbackEvent
from rl_lib.tracking.callbacks.model_checkpoint import ModelCheckpointCallback
from rl_lib.tracking.config.callbacks.model_checkpoint import (
    ModelCheckpointCallbackSettings,
)
from rl_lib.tracking.sinks.base import MetricsSink


class _RecordingLogger(MetricsSink):
    def __init__(self):
        self.logged_models = []
        self.logged_state_dicts = []

    def log_metrics(self, metrics, step):
        pass

    def log_model(self, model, artifact_path="model"):
        self.logged_models.append((model, artifact_path))

    def log_state_dict(self, state_dict, artifact_path="checkpoints"):
        self.logged_state_dicts.append((state_dict, artifact_path))

    def log_artifact(self, local_path: str, artifact_path: str | None = None) -> None:
        pass

    def log_config(
        self, config: dict, artifact_path: str = "config/run_config.yaml"
    ) -> None:
        pass

    def log_evaluation(
        self,
        results: dict[str, Any],
        artifact_path: str = "evaluation/final_results.json",
    ) -> None:
        pass

    def log_parameters(self, parameters: dict[str, Any]) -> None:
        pass


def test_periodic_checkpoint_uses_logger_and_rollout_step_interval():
    state_dict = {"weight": T.tensor([1.0])}

    class Network:
        def state_dict(self):
            return state_dict

    logger = _RecordingLogger()
    callback = ModelCheckpointCallback(
        logger, ModelCheckpointCallbackSettings(interval=3), Network()
    )

    for step in range(1, 8):
        callback.on_event(CallbackEvent.ENV_STEP, step=step)

    assert logger.logged_state_dicts == [
        (state_dict, "checkpoints/step_3"),
        (state_dict, "checkpoints/step_6"),
    ]


def test_final_callback_logs_model_and_state_dict_through_loggers():
    state_dict = {"weight": T.tensor([1.0])}

    class Network:
        def state_dict(self):
            return state_dict

    network = Network()
    logger = _RecordingLogger()
    callback = ModelCheckpointCallback(
        logger, ModelCheckpointCallbackSettings(), network
    )

    callback.on_event(CallbackEvent.ROLLOUT_END, step=0)

    assert logger.logged_models == [(network, "final_model")]
    assert logger.logged_state_dicts == [(state_dict, "final_state_dict")]


def test_periodic_checkpoint_waits_until_the_configured_interval():
    logger = _RecordingLogger()
    callback = ModelCheckpointCallback(
        logger, ModelCheckpointCallbackSettings(interval=3), SimpleNamespace()
    )

    callback.on_event(CallbackEvent.ENV_STEP, step=1)

    assert logger.logged_state_dicts == []
