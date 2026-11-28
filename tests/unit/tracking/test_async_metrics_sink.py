"""Tests for asynchronous scalar metric writes."""

import logging
from types import SimpleNamespace
from threading import Event, Thread
from unittest.mock import Mock

import pytest

from rl_lib.tracking.builder import build_metrics_logger
from rl_lib.tracking.sinks.async_artifacts import AsyncArtifactsSink
from rl_lib.tracking.sinks.async_metrics import AsyncMetricsSink
from rl_lib.tracking.sinks.mlflow_sink import mlflow_run_writer


def test_writer_preserves_fifo_steps_and_drains_before_inner_close():
    writes = []
    events = []
    inner = Mock()
    inner.close.side_effect = lambda status: events.append(("close", status))

    def writer(metrics, step, timestamp_ms):
        writes.append((metrics, step, timestamp_ms))
        events.append(("write", step))

    sink = AsyncMetricsSink(inner, writer, maxsize=4)
    sink.log_metrics({"loss": 1.0}, step=11)
    sink.log_metrics({"loss": 2.0}, step=12)
    sink.close(status="FAILED")
    sink.close(status="FINISHED")

    assert [record[1] for record in writes] == [11, 12]
    assert all(record[2] > 0 for record in writes)
    assert events[-1] == ("close", "FAILED")
    assert events[:-1] == [("write", 11), ("write", 12)]
    assert sink.enqueued == 2
    assert sink.written == 2
    assert sink.queue_depth == 0
    inner.close.assert_called_once_with(status="FAILED")
    with pytest.raises(RuntimeError, match="closed"):
        sink.log_metrics({"loss": 3.0}, step=13)


def test_slow_writer_does_not_block_producer_flushes():
    writer_started = Event()
    release_writer = Event()
    producer_finished = Event()
    inner = Mock()

    def writer(metrics, step, timestamp_ms):
        writer_started.set()
        assert release_writer.wait(timeout=2)

    sink = AsyncMetricsSink(inner, writer, maxsize=4)
    sink.log_metrics({"loss": 1.0}, step=1)
    assert writer_started.wait(timeout=1)

    def enqueue_remaining():
        sink.log_metrics({"loss": 2.0}, step=2)
        sink.log_metrics({"loss": 3.0}, step=3)
        producer_finished.set()

    producer = Thread(target=enqueue_remaining)
    producer.start()
    try:
        assert producer_finished.wait(timeout=1)
        assert sink.enqueued == 3
    finally:
        release_writer.set()
        producer.join(timeout=1)
        sink.close()


def test_full_queue_drops_newest_record_and_counts_it():
    writer_started = Event()
    release_writer = Event()
    writes = []

    def writer(metrics, step, timestamp_ms):
        writes.append(step)
        if step == 1:
            writer_started.set()
            assert release_writer.wait(timeout=2)

    sink = AsyncMetricsSink(Mock(), writer, maxsize=1)
    sink.log_metrics({"loss": 1.0}, step=1)
    assert writer_started.wait(timeout=1)
    sink.log_metrics({"loss": 2.0}, step=2)
    sink.log_metrics({"loss": 3.0}, step=3)
    assert sink.enqueued == 2
    assert sink.dropped == 1
    assert sink.max_queue_depth == 1

    release_writer.set()
    sink.close()

    assert writes == [1, 2]


def test_worker_failure_is_counted_and_worker_continues(caplog):
    writes = []

    def writer(metrics, step, timestamp_ms):
        if step == 1:
            raise OSError("transient tracking failure")
        writes.append(step)

    sink = AsyncMetricsSink(Mock(), writer)
    sink.log_metrics({"loss": 1.0}, step=1)
    sink.log_metrics({"loss": 2.0}, step=2)
    sink.close()

    assert sink.failures == 1
    assert writes == [2]
    assert "Async metric write failed at step 1" in caplog.text


def test_enqueued_payload_is_isolated_from_caller_mutation():
    release_writer = Event()
    writer_started = Event()
    writes = []

    def writer(metrics, step, timestamp_ms):
        writer_started.set()
        assert release_writer.wait(timeout=2)
        writes.append(metrics)

    sink = AsyncMetricsSink(Mock(), writer)
    metrics = {"loss": 1.0}
    sink.log_metrics(metrics, step=4)
    assert writer_started.wait(timeout=1)
    metrics["loss"] = 99.0
    release_writer.set()
    sink.close()

    assert writes == [{"loss": 1.0}]


def test_sync_mode_writes_inline():
    writes = []
    inner = Mock()
    sink = AsyncMetricsSink(
        inner,
        lambda metrics, step, timestamp_ms: writes.append((metrics, step)),
        sync=True,
    )

    sink.log_metrics({"loss": 1.0}, step=7)

    assert writes == [({"loss": 1.0}, 7)]
    assert sink.enqueued == 1
    sink.close()


def test_sync_mode_counts_and_propagates_writer_failure():
    def fail_writer(metrics, step, timestamp_ms):
        raise OSError("write failed")

    sink = AsyncMetricsSink(
        Mock(),
        fail_writer,
        sync=True,
    )

    with pytest.raises(OSError, match="write failed"):
        sink.log_metrics({"loss": 1.0}, step=7)

    assert sink.failures == 1
    sink.close()


def test_mlflow_writer_uses_captured_run_id_and_metric_metadata(monkeypatch):
    import rl_lib.tracking.sinks.mlflow_sink as mlflow_sink

    calls = []

    class FakeClient:
        def log_batch(self, run_id, metrics):
            calls.append((run_id, metrics))

    monkeypatch.setattr(mlflow_sink, "MlflowClient", FakeClient)
    writer = mlflow_run_writer("captured-run")
    writer({"loss": 1.25, "reward": -2.0}, step=19, timestamp_ms=123456)

    run_id, metrics = calls[0]
    assert run_id == "captured-run"
    assert [
        (metric.key, metric.value, metric.timestamp, metric.step)
        for metric in metrics
    ] == [
        ("loss", 1.25, 123456, 19),
        ("reward", -2.0, 123456, 19),
    ]


def test_builder_wraps_mlflow_and_local_sinks(monkeypatch, tmp_path):
    import rl_lib.tracking.builder as builder

    class FakeMLflowSink:
        run_id = "run-1"

        def log_metrics(self, metrics, step=None):
            pass

        def close(self, status="FINISHED"):
            pass

    monkeypatch.setattr(builder, "MLflowMetricsSink", lambda **kwargs: FakeMLflowSink())
    monkeypatch.setattr(
        builder,
        "mlflow_run_writer",
        lambda run_id: lambda metrics, step, timestamp_ms: None,
    )

    settings = Mock(
        mlflow=True,
        console=True,
        async_io=SimpleNamespace(
            metrics=SimpleNamespace(enabled=True, maxsize=7),
            artifacts=SimpleNamespace(enabled=True, maxsize=8),
        ),
        log_system_metrics=False,
    )
    run_paths = Mock(
        experiment="test",
        session_id="session-1",
        algorithm="ppo",
        artifacts_dir=tmp_path,
    )

    logger = build_metrics_logger(settings, run_paths)
    try:
        assert len(logger._sinks) == 2
        assert all(isinstance(sink, AsyncArtifactsSink) for sink in logger._sinks)
        assert all(
            isinstance(sink.inner, AsyncMetricsSink) and not sink.inner.sync
            for sink in logger._sinks
        )
    finally:
        logger.close()


@pytest.mark.parametrize("maxsize", [0, -1])
def test_queue_size_must_be_positive(maxsize):
    with pytest.raises(ValueError, match="positive"):
        AsyncMetricsSink(Mock(), lambda metrics, step, timestamp_ms: None, maxsize)


def test_idle_worker_periodically_logs_health(monkeypatch):
    import rl_lib.tracking.sinks.async_metrics as async_metrics

    health_logged = Event()

    class HealthHandler(logging.Handler):
        def emit(self, record):
            if "Async metric sink health" in record.getMessage():
                health_logged.set()

    sink_logger = logging.getLogger(async_metrics.__name__)
    handler = HealthHandler()
    previous_level = sink_logger.level
    sink_logger.setLevel(logging.INFO)
    sink_logger.addHandler(handler)
    monkeypatch.setattr(async_metrics, "_HEALTH_LOG_INTERVAL_SECONDS", 0.01)
    sink = AsyncMetricsSink(Mock(), lambda metrics, step, timestamp_ms: None)
    try:
        assert health_logged.wait(timeout=1)
    finally:
        sink.close()
        sink_logger.removeHandler(handler)
        sink_logger.setLevel(previous_level)
