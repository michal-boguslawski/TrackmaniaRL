"""Tests for the current callback dispatcher and implemented callbacks."""

import gymnasium as gym
import pytest
import torch as T

from rl_lib.tracking.callbacks.base import Callback, CallbackEvent, CallbackList
from rl_lib.tracking.callbacks.metrics_logger import MetricsLoggingCallback
from rl_lib.tracking.callbacks.utils import stop_video_recording
from rl_lib.tracking.config.callbacks.metrics_logger import MetricsCallbackSettings
from rl_lib.tracking.sinks.base import MetricsSink


class _Sink(MetricsSink):
    def __init__(self):
        self.metrics = []

    def log_metrics(self, metrics, step=None):
        self.metrics.append((dict(metrics), step))

    def log_parameters(self, parameters):
        pass

    def log_config(self, config, artifact_path="config/run_config.yaml"):
        pass

    def log_evaluation(self, results, artifact_path="evaluation/final_results.json"):
        pass

    def log_model(self, model, artifact_path="model", registered_model_name=None):
        pass

    def log_state_dict(self, state_dict, artifact_path="checkpoints"):
        pass

    def log_artifact(self, local_path, artifact_path=None):
        pass


class _EventCallback(Callback):
    def __init__(self, label, calls):
        self.label = label
        self.calls = calls

    def on_event(self, event, **kwargs):
        self.calls.append((self.label, event, kwargs))

    def flush(self):
        self.calls.append((self.label, "flush", {}))


def test_callback_list_dispatches_in_order_and_flushes_in_order():
    calls = []
    callbacks = CallbackList([_EventCallback("first", calls), _EventCallback("second", calls)])

    callbacks.on_event(CallbackEvent.ENV_STEP, step=3, info={})
    callbacks.flush()

    assert calls == [
        ("first", CallbackEvent.ENV_STEP, {"step": 3, "info": {}}),
        ("second", CallbackEvent.ENV_STEP, {"step": 3, "info": {}}),
        ("first", "flush", {}),
        ("second", "flush", {}),
    ]


def test_callback_list_can_be_empty():
    callbacks = CallbackList()
    callbacks.on_event(CallbackEvent.ROLLOUT_END, step=0)
    callbacks.flush()


def test_metrics_callback_averages_and_prefixes_at_selected_boundary():
    sink = _Sink()
    callback = MetricsLoggingCallback(
        sink,
        MetricsCallbackSettings(granularity=CallbackEvent.EPOCH_END),
    )

    callback.on_event(
        CallbackEvent.MINIBATCH_END,
        step=9,
        metrics={"loss": T.tensor(1.0), "ratio": T.tensor(2.0)},
    )
    callback.on_event(
        CallbackEvent.EPOCH_END,
        step=10,
        metrics={"loss": T.tensor(3.0), "ratio": T.tensor(4.0)},
    )
    callback.flush()

    assert sink.metrics == [
        ({"train/loss": 2.0, "train/ratio": 3.0}, 10)
    ]


def test_metrics_callback_rejects_non_tensor_and_attached_metrics():
    sink = _Sink()
    callback = MetricsLoggingCallback(sink, MetricsCallbackSettings())

    with pytest.raises(TypeError, match="must be a tensor"):
        callback.on_event(CallbackEvent.MINIBATCH_END, metrics={"bad": 1.0})
    with pytest.raises(ValueError, match="must be detached"):
        callback.on_event(
            CallbackEvent.MINIBATCH_END,
            metrics={"bad": T.tensor(1.0, requires_grad=True)},
        )


def test_metrics_callback_requires_scalar_tensors_at_aggregation():
    sink = _Sink()
    callback = MetricsLoggingCallback(
        sink,
        MetricsCallbackSettings(granularity=CallbackEvent.EPOCH_END),
    )
    callback.on_event(
        CallbackEvent.MINIBATCH_END,
        step=1,
        metrics={"vector": T.ones(2)},
    )

    with pytest.raises(ValueError, match="zero-dimensional"):
        callback.on_event(CallbackEvent.EPOCH_END, step=2)


class _Recorder(gym.Env):
    def __init__(self, name):
        self.video_folder = "videos"
        self._video_name = name
        self.stopped = 0

    def stop_recording(self):
        self.stopped += 1


def test_stop_video_recording_finds_the_outermost_recorder():
    inner = _Recorder("inner")
    outer = _Recorder("outer")
    env = gym.Wrapper(gym.Wrapper(inner))
    env = gym.Wrapper(env)
    env = gym.Wrapper(outer)

    assert stop_video_recording(env).as_posix() == "videos/outer.mp4"
    assert (outer.stopped, inner.stopped) == (1, 0)


def test_stop_video_recording_returns_none_without_a_recorder(caplog):
    with caplog.at_level("WARNING"):
        assert stop_video_recording(gym.Env()) is None
    assert "No RecordVideo wrapper found" in caplog.text
