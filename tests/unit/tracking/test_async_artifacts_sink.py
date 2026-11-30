"""Tests for asynchronous artifact writes and immutable checkpoint snapshots."""

from threading import Event, Thread
from time import sleep
from unittest.mock import Mock

import torch as T

from rl_lib.tracking.sinks.async_artifacts import AsyncArtifactsSink
from rl_lib.tracking.sinks.async_metrics import AsyncMetricsSink
from rl_lib.tracking.sinks.mlflow_sink import MLflowMetricsSink


def test_state_dict_is_snapshotted_before_enqueueing():
    first_artifact_started = Event()
    release_artifact = Event()
    saved = []
    inner = Mock()

    def block_first_artifact(*args, **kwargs):
        first_artifact_started.set()
        assert release_artifact.wait(timeout=2)

    inner.log_artifact.side_effect = block_first_artifact
    inner.log_state_dict.side_effect = lambda state_dict, **kwargs: saved.append(
        {key: value.clone() for key, value in state_dict.items()}
    )
    sink = AsyncArtifactsSink(inner, maxsize=2)
    expected = T.tensor([1.0, 2.0])
    source = {"weight": expected.clone()}
    try:
        sink.log_artifact("/tmp/slow-upload")
        assert first_artifact_started.wait(timeout=1)
        sink.log_state_dict(source, artifact_path="checkpoints/step_3")
        source["weight"].fill_(99.0)
    finally:
        release_artifact.set()
        sink.close()

    assert len(saved) == 1
    T.testing.assert_close(saved[0]["weight"], expected)
    inner.log_state_dict.assert_called_once()
    assert sink.written == 2


def test_slow_artifact_does_not_block_metric_writer():
    artifact_started = Event()
    release_artifact = Event()
    metric_written = Event()
    backend = Mock()

    def block_artifact(*args, **kwargs):
        artifact_started.set()
        assert release_artifact.wait(timeout=2)

    backend.log_artifact.side_effect = block_artifact
    metric_sink = AsyncMetricsSink(
        backend,
        lambda metrics, step, timestamp_ms: metric_written.set(),
    )
    sink = AsyncArtifactsSink(metric_sink)
    try:
        sink.log_artifact("/tmp/slow-upload")
        assert artifact_started.wait(timeout=1)
        sink.log_metrics({"loss": 1.0}, step=5)
        assert metric_written.wait(timeout=1)
        assert not release_artifact.is_set()
    finally:
        release_artifact.set()
        sink.close()


def test_full_artifact_queue_backpressure_does_not_hold_metrics_lock():
    artifact_started = Event()
    release_artifact = Event()
    metric_written = Event()
    metric_forwarded = Event()
    enqueue_started = Event()
    backend = Mock()

    def block_artifact(*args, **kwargs):
        artifact_started.set()
        assert release_artifact.wait(timeout=2)

    backend.log_artifact.side_effect = block_artifact
    metric_sink = AsyncMetricsSink(
        backend,
        lambda metrics, step, timestamp_ms: metric_written.set(),
    )
    sink = AsyncArtifactsSink(metric_sink, maxsize=1, block_timeout=0.5)
    producer = None
    metric_producer = None
    try:
        sink.log_artifact("/tmp/active")
        assert artifact_started.wait(timeout=1)
        sink.log_artifact("/tmp/queued")

        def submit_with_backpressure():
            enqueue_started.set()
            sink.log_artifact("/tmp/backpressured")

        producer = Thread(target=submit_with_backpressure)
        producer.start()
        assert enqueue_started.wait(timeout=1)
        sleep(0.02)

        def flush_metric():
            sink.log_metrics({"loss": 1.0}, step=1)
            metric_forwarded.set()

        metric_producer = Thread(target=flush_metric)
        metric_producer.start()
        assert metric_forwarded.wait(timeout=0.2)
        assert metric_written.wait(timeout=1)
    finally:
        release_artifact.set()
        if producer is not None:
            producer.join(timeout=1)
        if metric_producer is not None:
            metric_producer.join(timeout=1)
        sink.close()


def test_artifact_queue_times_out_when_full_and_reports_drop():
    writer_started = Event()
    release_writer = Event()
    inner = Mock()

    def slow_artifact(*args, **kwargs):
        writer_started.set()
        assert release_writer.wait(timeout=2)

    inner.log_artifact.side_effect = slow_artifact
    sink = AsyncArtifactsSink(inner, maxsize=1, block_timeout=0.01)
    try:
        sink.log_artifact("/tmp/active")
        assert writer_started.wait(timeout=1)
        sink.log_artifact("/tmp/queued")
        sink.log_artifact("/tmp/dropped")
        assert sink.enqueued == 2
        assert sink.dropped == 1
        assert sink.max_queue_depth == 1
    finally:
        release_writer.set()
        sink.close()

    assert sink.written == 2


def test_artifact_failures_are_counted_and_close_drains_before_inner_close():
    events = []
    inner = Mock()
    inner.log_evaluation.side_effect = lambda *args, **kwargs: events.append("write")
    inner.close.side_effect = lambda status: events.append(("close", status))
    sink = AsyncArtifactsSink(inner)

    sink.log_evaluation({"return": 1.0})
    sink.close(status="FAILED")
    sink.close(status="FINISHED")

    assert events == ["write", ("close", "FAILED")]
    assert sink.written == 1
    inner.close.assert_called_once_with(status="FAILED")


def test_artifact_worker_failure_is_reported_and_sync_mode_is_inline(caplog):
    failing_inner = Mock()
    failing_inner.log_artifact.side_effect = OSError("upload failed")
    failed_sink = AsyncArtifactsSink(failing_inner)
    failed_sink.log_artifact("/tmp/fail")
    failed_sink.close()
    assert failed_sink.failures == 1
    assert "Async artifact write failed (artifact)" in caplog.text

    inner = Mock()
    sync_sink = AsyncArtifactsSink(inner, sync=True)
    sync_sink.log_artifact("/tmp/immediate")
    inner.log_artifact.assert_called_once_with(
        "/tmp/immediate", artifact_path=None
    )
    assert sync_sink.written == 1
    sync_sink.close()


def test_mlflow_artifact_methods_use_explicit_run_id_and_normalized_paths(
    tmp_path,
):
    calls = []

    class Client:
        def log_artifact(self, run_id, local_path, artifact_path=None):
            calls.append(
                ("artifact", run_id, artifact_path, T.load(local_path, weights_only=True))
                if local_path.endswith(".pth")
                else ("file", run_id, artifact_path, local_path)
            )

        def log_dict(self, run_id, dictionary, artifact_file):
            calls.append(("dict", run_id, artifact_file, dictionary))

        def log_table(self, run_id, data, artifact_file):
            calls.append(("table", run_id, data, artifact_file))

    sink = object.__new__(MLflowMetricsSink)
    sink._run_id = "captured-run"
    sink._closed = False
    sink._client = Client()

    sink.log_state_dict(
        {"weight": T.tensor([3.0])},
        artifact_path="checkpoints/step_4",
    )
    local_file = tmp_path / "video.mp4"
    local_file.write_bytes(b"video")
    sink.log_artifact(str(local_file), artifact_path="videos/step_4")
    sink.log_evaluation({"return": 2.0}, artifact_path="evaluation/final.json")

    assert calls[0][:3] == (
        "artifact",
        "captured-run",
        "checkpoints/step_0000004",
    )
    T.testing.assert_close(calls[0][3]["weight"], T.tensor([3.0]))
    assert calls[1][:3] == ("file", "captured-run", "videos/step_0000004")
    assert calls[2] == (
        "table",
        "captured-run",
        {"return": 2.0},
        "evaluation/final.json",
    )
