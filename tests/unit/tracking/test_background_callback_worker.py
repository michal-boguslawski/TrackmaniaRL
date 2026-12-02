"""Tests for single-flight callback worker lifecycle and scheduling."""

from threading import Event, Thread, get_ident
from types import SimpleNamespace

import pytest

from rl_lib.envs.settings.env import EnvironmentSettings
from rl_lib.evaluation.models import EpisodeResult
from rl_lib.paths import RunPaths
from rl_lib.tracking.callbacks.background import SingleFlightWorker
from rl_lib.tracking.callbacks.base import CallbackEvent
from rl_lib.tracking.callbacks.record_video import RecordVideoCallback
from rl_lib.tracking.config.callbacks.record_video import RecordVideoCallbackSettings
from rl_lib.tracking.sinks.base import MetricsSink


class _Sink(MetricsSink):
    """Capture writes produced by the background video callback."""

    def __init__(self):
        self.metrics = []
        self.artifacts = []

    def log_metrics(self, metrics, step=None):
        self.metrics.append((metrics, step))

    def log_parameters(self, parameters):
        pass

    def log_config(self, config, artifact_path=None):
        pass

    def log_evaluation(self, results, artifact_path=None):
        pass

    def log_model(self, model, artifact_path=None, registered_model_name=None):
        pass

    def log_state_dict(self, state_dict, artifact_path=None):
        pass

    def log_artifact(self, local_path, artifact_path=None):
        self.artifacts.append((local_path, artifact_path))


class _Policy:
    """Minimal policy double that tracks snapshot ownership."""

    def __init__(self):
        self.snapshot_threads = []

    def fork(self):
        self.snapshot_threads.append(get_ident())
        return object()


def test_worker_skips_overlapping_triggers_and_owns_resource_lifecycle():
    started = Event()
    release = Event()
    calls = []
    resource_threads = []
    job_threads = []
    prepare_calls = []

    class _Resource:
        pass

    def create_resource():
        resource_threads.append(("create", get_ident()))
        return _Resource()

    def close_resource(resource):
        resource_threads.append(("close", get_ident()))

    worker = SingleFlightWorker(
        create_resource,
        close_resource,
        name="test evaluation",
    )

    def prepare():
        prepare_calls.append(True)

        def run(resource):
            calls.append(resource)
            job_threads.append(get_ident())
            started.set()
            assert release.wait(timeout=2)

        return run

    assert worker.submit(prepare)
    assert started.wait(timeout=2)
    assert not worker.submit(prepare)
    release.set()
    worker.close()
    worker.close()

    assert len(calls) == 1
    assert len(prepare_calls) == 1
    assert worker.accepted == 1
    assert worker.skipped == 1
    assert resource_threads[0][0] == "create"
    assert resource_threads[1][0] == "close"
    assert resource_threads[0][1] == resource_threads[1][1]
    assert job_threads == [resource_threads[0][1]]
    assert resource_threads[0][1] != get_ident()


def test_worker_queues_must_run_job_behind_active_job():
    started = Event()
    release = Event()
    calls = []
    worker_threads = []
    prepare_threads = []
    worker = SingleFlightWorker(
        lambda: object(),
        lambda _resource: None,
        name="test evaluation",
    )

    def prepare(name):
        prepare_threads.append((name, get_ident()))

        def run(_resource):
            calls.append(name)
            worker_threads.append(get_ident())
            if name == "periodic":
                started.set()
                assert release.wait(timeout=2)

        return run

    assert worker.submit(lambda: prepare("periodic"))
    assert started.wait(timeout=2)
    assert worker.submit(lambda: prepare("final"), must_run=True)
    assert not worker.submit(lambda: prepare("extra periodic"))
    assert worker.accepted == 2
    assert worker.skipped == 1

    closer = Thread(target=worker.close)
    closer.start()
    release.set()
    closer.join(timeout=2)
    assert not closer.is_alive()

    assert calls == ["periodic", "final"]
    assert len(set(worker_threads)) == 1
    assert all(thread == get_ident() for _, thread in prepare_threads)
    assert all(thread != get_ident() for thread in worker_threads)


def test_worker_surfaces_job_failure_after_closing_resource():
    closed = Event()
    worker = SingleFlightWorker(
        lambda: object(),
        lambda _resource: closed.set(),
        name="failing evaluation",
    )

    def fail_job(_resource):
        raise ValueError("failed job")

    assert worker.submit(lambda: fail_job)

    with pytest.raises(RuntimeError, match="1 failure") as exc_info:
        worker.close()

    assert isinstance(exc_info.value.__cause__, ValueError)
    assert closed.is_set()


def test_video_callback_runs_and_closes_its_environment_on_worker(
    monkeypatch, tmp_path
):
    started = Event()
    release = Event()
    worker_calls = []
    sink = _Sink()
    policy = _Policy()

    class _Environment:
        def __init__(self):
            self.env = SimpleNamespace(envs=[object()])

        def close(self):
            worker_calls.append(("close", get_ident()))

    environment = _Environment()

    def make_env(config, device):
        worker_calls.append(("create", get_ident()))
        return environment

    def run_inference(policy, env, **kwargs):
        worker_calls.append(("step", get_ident()))
        started.set()
        assert release.wait(timeout=2)
        return [EpisodeResult(reward=1.0, length=2)]

    def stop_recording(env):
        worker_calls.append(("stop", get_ident()))
        return tmp_path / "recording.mp4"

    monkeypatch.setattr(
        "rl_lib.tracking.callbacks.record_video.make_env",
        make_env,
    )
    monkeypatch.setattr(
        "rl_lib.tracking.callbacks.record_video.run_inference",
        run_inference,
    )
    monkeypatch.setattr(
        "rl_lib.tracking.callbacks.record_video.stop_video_recording",
        stop_recording,
    )
    callback = RecordVideoCallback(
        logger=sink,
        config=RecordVideoCallbackSettings(interval=1),
        base_env=EnvironmentSettings(id="unused", num_envs=1),
        run_paths=RunPaths(tmp_path, "test", "experiment", "ppo"),
    )

    callback.on_event(CallbackEvent.ENV_STEP, step=1, policy=policy)
    assert started.wait(timeout=2)
    callback.on_event(CallbackEvent.ENV_STEP, step=2, policy=policy)
    assert callback._worker.skipped == 1
    assert len(policy.snapshot_threads) == 1

    release.set()
    callback.close()

    worker_thread = worker_calls[0][1]
    assert [operation for operation, _ in worker_calls] == [
        "create",
        "step",
        "stop",
        "close",
    ]
    assert all(thread == worker_thread for _, thread in worker_calls)
    assert worker_thread != get_ident()
    assert sink.metrics == [
        (
            {
                "video/episode/reward": 1.0,
                "video/episode/length": 2,
                "video/episode/std": 0.0,
            },
            1,
        )
    ]
    assert sink.artifacts == [(str(tmp_path / "recording.mp4"), "videos")]
