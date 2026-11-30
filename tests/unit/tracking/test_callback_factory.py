"""Tests for the current callback registry."""

from rl_lib.tracking.callbacks.episode_statistics import EpisodeStatisticLoggerCallback
from rl_lib.tracking.callbacks.evaluate import EvaluationCallback
from rl_lib.tracking.callbacks.metrics_logger import MetricsLoggingCallback
from rl_lib.tracking.callbacks.model_checkpoint import ModelCheckpointCallback
from rl_lib.tracking.callbacks.record_video import RecordVideoCallback
from rl_lib.tracking.callbacks.registry import CALLBACK_REGISTRY


def test_registry_maps_configured_callback_names_to_current_classes():
    assert CALLBACK_REGISTRY == {
        "metrics_logger": MetricsLoggingCallback,
        "episode_statistics": EpisodeStatisticLoggerCallback,
        "record_video": RecordVideoCallback,
        "evaluation": EvaluationCallback,
        "model_checkpoint": ModelCheckpointCallback,
    }


def test_every_registered_callback_uses_the_shared_callback_interface():
    from rl_lib.tracking.callbacks.base import Callback

    assert all(issubclass(callback, Callback) for callback in CALLBACK_REGISTRY.values())
