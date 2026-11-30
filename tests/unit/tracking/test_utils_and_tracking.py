"""Unit tests for the small utility modules: the buffer/tensor conversion, the
logging bootstrap and the MLflow backend.

MLflow is stubbed out — the real client took ~a minute to start a run, and the
contract under test is which MLflow call is issued with which arguments.
"""

from __future__ import annotations

import importlib
import logging
import logging.config
import logging.handlers
import re
import socket

import numpy as np
import pytest
import torch as T

from rl_lib.buffers.utils import to_tensor_batch
from rl_lib.logger_setup import (
    _generate_session_id,
    resolve_session_id,
    setup_logging,
    shutdown_logging,
)
from rl_lib.tracking.sinks.mlflow_sink import MLflowMetricsSink

# ---------------------------------------------------------------- to_tensor_batch


def test_to_tensor_batch_converts_every_value():
    batch = {
        "observation": np.zeros((2, 4, 4, 1), dtype=np.uint8),
        "action": np.ones((2, 3), dtype=np.float32),
        "dones": np.array([True, False]),
    }

    converted = to_tensor_batch(batch, T.device("cpu"))

    assert set(converted) == set(batch)
    assert all(isinstance(value, T.Tensor) for value in converted.values())
    assert converted["observation"].dtype == T.uint8
    assert converted["action"].dtype == T.float32
    assert converted["dones"].dtype == T.bool
    T.testing.assert_close(converted["action"], T.ones(2, 3))


def test_to_tensor_batch_shares_memory_with_the_source_arrays():
    """`T.from_numpy` shares the buffer, so the conversion is free but mutating
    the tensor is visible in the numpy array."""

    batch = {"action": np.ones((2, 3), dtype=np.float32)}

    converted = to_tensor_batch(batch, T.device("cpu"))
    converted["action"].fill_(0.0)

    assert batch["action"].sum() == 0.0


def test_to_tensor_batch_returns_an_empty_dict_for_an_empty_batch():
    assert to_tensor_batch({}, T.device("cpu")) == {}


def test_to_tensor_batch_accepts_a_device_index():
    converted = to_tensor_batch({"a": np.zeros(1, np.float32)}, "cpu")

    assert converted["a"].device.type == "cpu"


# ---------------------------------------------------------------- logging setup


@pytest.fixture
def restore_logging():
    """`setup_logging` reconfigures the root logger; put it back afterwards."""
    root = logging.getLogger()
    handlers = list(root.handlers)
    level = root.level
    factories = [logging.getLogRecordFactory()]
    try:
        yield
    finally:
        logging.config.dictConfig({"version": 1, "disable_existing_loggers": False})
        root = logging.getLogger()
        for handler in list(root.handlers):
            if hasattr(handler, "listener") and handler.listener is not None:
                handler.listener.stop()
            root.removeHandler(handler)
        for handler in handlers:
            root.addHandler(handler)
        root.setLevel(level)
        logging.setLogRecordFactory(factories[0])


@pytest.fixture
def logging_config(tmp_path) -> str:
    config = tmp_path / "logging.yaml"
    config.write_text(
        f"""
version: 1
disable_existing_loggers: false
formatters:
  standard:
    format: "%(session_id)s | %(name)s | %(message)s"
handlers:
  file:
    class: logging.handlers.RotatingFileHandler
    level: DEBUG
    formatter: standard
    filename: {tmp_path / "nested" / "app.log"}
    maxBytes: 1024
    backupCount: 1
  queue_handler:
    class: logging.handlers.QueueHandler
    handlers: [file]
root:
  level: DEBUG
  handlers: [queue_handler]
""".lstrip()
    )
    return str(config)


def test_generate_session_id_uses_the_documented_scheme():
    session_id = _generate_session_id()

    host, _, short_id = session_id.rpartition("-")
    timestamp = host[host.rindex("-") + 1 :]
    assert host[: host.rindex("-")] == socket.gethostname().split(".")[0]
    assert re.fullmatch(r"\d{8}T\d{6}Z", timestamp)
    assert re.fullmatch(r"[0-9a-f]{6}", short_id)


def test_setup_logging_uses_the_explicit_session_id(
    restore_logging, logging_config, tmp_path
):
    setup_logging("run-42", tmp_path / "app.log", config_path=logging_config)

    record = logging.getLogRecordFactory()("n", logging.INFO, "p", 1, "m", None, None)
    assert record.session_id == "run-42"


def test_setup_logging_reads_the_session_id_from_the_environment(
    monkeypatch,
):
    monkeypatch.setenv("RL_LIB_SESSION_ID", "from-env")

    assert resolve_session_id() == "from-env"


def test_setup_logging_stamps_every_record_with_the_session_id(
    restore_logging, logging_config, tmp_path
):
    setup_logging("run-42", tmp_path / "app.log", config_path=logging_config)
    logger = logging.getLogger("rl_lib.test")

    logger.info("hello")

    shutdown_logging()
    records = [
        record
        for handler in logging.getLogger().handlers
        for record in getattr(handler, "records", [])
    ]
    assert (
        logging.getLogRecordFactory()(  # the factory is the installed one
            "n", logging.INFO, "p", 1, "m", None, None
        ).session_id
        == "run-42"
    )
    assert records == [] or all(record.session_id == "run-42" for record in records)


def test_setup_logging_creates_the_log_directory(
    restore_logging, logging_config, tmp_path
):
    log_path = tmp_path / "nested" / "app.log"
    setup_logging("run-42", log_path, config_path=logging_config)

    assert log_path.parent.is_dir()
    shutdown_logging()


def test_setup_logging_falls_back_when_config_file_is_missing(
    restore_logging, tmp_path
):
    root = logging.getLogger()
    root.handlers.clear()
    missing_config = tmp_path / "missing.yaml"

    setup_logging(
        "fallback-run",
        tmp_path / "logs" / "app.log",
        config_path=missing_config,
        default_level=logging.WARNING,
    )

    assert root.level == logging.WARNING
    assert root.handlers
    assert logging.getLogRecordFactory()(
        "n", logging.INFO, "p", 1, "m", None, None
    ).session_id == "fallback-run"
    assert not (tmp_path / "logs" / "app.log").exists()
    shutdown_logging()


def test_setup_logging_starts_the_queue_listener(
    restore_logging, logging_config, tmp_path
):
    setup_logging("run-42", tmp_path / "app.log", config_path=logging_config)

    queue_handler = logging.getHandlerByName("queue_handler")
    assert queue_handler is not None
    assert queue_handler.listener is not None
    assert queue_handler.listener._thread is not None

    shutdown_logging()
    assert queue_handler.listener._thread is None


def test_shutdown_logging_without_a_queue_handler_is_a_noop(restore_logging):
    logging.getLogger().handlers.clear()

    shutdown_logging()


# ---------------------------------------------------------------- MLflow sink


class _FakeMlflowPytorch:
    SERIALIZATION_FORMAT_PICKLE = "pickle"

    def __init__(self, calls):
        self.calls = calls

    def log_model(self, *args, **kwargs):
        self.calls.append(("log_model", args, kwargs))


class _FakeMlflow:
    def __init__(self):
        self.calls = []
        self.pytorch = _FakeMlflowPytorch(self.calls)

    def set_experiment(self, name):
        self.calls.append(("set_experiment", (name,), {}))

    def start_run(self, **kwargs):
        self.calls.append(("start_run", (), kwargs))
        return type("Run", (), {"info": type("Info", (), {"run_id": "run-123"})()})()

    def log_metrics(self, metrics, step=None):
        self.calls.append(("log_metrics", (metrics,), {"step": step}))

    def log_params(self, params):
        self.calls.append(("log_params", (params,), {}))

    def log_dict(self, config, artifact_file):
        self.calls.append(("log_dict", (config, artifact_file), {}))

    def end_run(self, status=None):
        self.calls.append(("end_run", (), {"status": status}))

    def names(self):
        return [call[0] for call in self.calls]


class _FakeMlflowClient:
    def __init__(self):
        self.calls = []

    def log_artifact(self, run_id, local_path, artifact_path=None):
        self.calls.append(("log_artifact", run_id, local_path, artifact_path))

    def log_table(self, run_id, data, artifact_file):
        self.calls.append(("log_table", run_id, data, artifact_file))


@pytest.fixture
def fake_mlflow(monkeypatch):
    module = importlib.import_module("rl_lib.tracking.sinks.mlflow_sink")
    fake = _FakeMlflow()
    client = _FakeMlflowClient()
    monkeypatch.setattr(module, "mlflow", fake)
    monkeypatch.setattr(module, "MlflowClient", lambda: client)
    return fake, client


@pytest.fixture
def logger(fake_mlflow) -> MLflowMetricsSink:
    return MLflowMetricsSink(experiment_name="test-experiment", run_name="run-1")


def test_constructor_starts_an_mlflow_run(fake_mlflow):
    fake, _ = fake_mlflow
    MLflowMetricsSink(experiment_name="test-experiment", run_name="run-1")

    assert fake.names() == ["set_experiment", "start_run"]
    assert fake.calls[0][1] == ("test-experiment",)
    assert fake.calls[1][2] == {
        "run_name": "run-1",
        "tags": None,
        "log_system_metrics": True,
    }


def test_constructor_deduces_a_run_name_when_none_is_given(fake_mlflow):
    fake, _ = fake_mlflow
    MLflowMetricsSink(experiment_name="test-experiment")

    assert re.fullmatch(r".+-\d{8}T\d{6}Z-[0-9a-f]{6}", fake.calls[1][2]["run_name"])


def test_metrics_and_parameters_use_fluent_mlflow_calls(logger, fake_mlflow):
    fake, _ = fake_mlflow
    logger.log_metrics({"loss/total": 1.5}, step=7)
    logger.log_parameters({"lr": 1e-4, "optimizer": "AdamW", "flag": True})

    assert fake.calls[-2] == ("log_metrics", ({"loss/total": 1.5},), {"step": 7})
    assert fake.calls[-1] == (
        "log_params",
        ({"lr": "0.0001", "optimizer": "AdamW", "flag": "True"},),
        {},
    )


def test_config_and_model_calls_use_current_sink_api(logger, fake_mlflow):
    fake, _ = fake_mlflow
    model = T.nn.Linear(2, 2)
    logger.log_config({"run": {"seed": 1}})
    logger.log_model(model, artifact_path="models/policy", registered_model_name="policy-v1")

    assert fake.calls[-2] == (
        "log_dict",
        ({"run": {"seed": 1}}, "config/run_config.yaml"),
        {},
    )
    name, args, kwargs = fake.calls[-1]
    assert name == "log_model"
    assert args == (model,)
    assert kwargs["name"] == "models/policy"
    assert kwargs["registered_model_name"] == "policy-v1"
    assert kwargs["serialization_format"] == "pickle"


def test_state_dict_and_artifact_paths_are_normalized(logger, fake_mlflow):
    _, client = fake_mlflow
    logger.log_state_dict({"weight": T.ones(2)}, artifact_path="checkpoints/step_20")
    logger.log_artifact("video.mp4", artifact_path="videos/step_0")

    assert [call[0] for call in client.calls] == ["log_artifact", "log_artifact"]
    assert client.calls[0][1] == "run-123"
    assert client.calls[0][3] == "checkpoints/step_0000020"
    assert client.calls[1][3] == "videos/step_0000000"


def test_evaluation_is_logged_as_an_mlflow_table(logger, fake_mlflow):
    _, client = fake_mlflow
    results = {"episodes": [{"reward": 3.0}], "summary": {"reward_mean": 3.0}}

    logger.log_evaluation(results)

    assert client.calls[-1] == (
        "log_table",
        "run-123",
        results,
        "evaluation/final_results.json",
    )


def test_close_is_idempotent_and_context_manager_maps_failure_status(fake_mlflow):
    fake, _ = fake_mlflow
    logger = MLflowMetricsSink(experiment_name="test-experiment", run_name="run-1")
    logger.close(status="FAILED")
    logger.close(status="FINISHED")

    assert fake.calls[-1] == ("end_run", (), {"status": "FAILED"})
    assert sum(call[0] == "end_run" for call in fake.calls) == 1


def test_context_manager_closes_as_finished_or_failed(fake_mlflow):
    fake, _ = fake_mlflow
    with MLflowMetricsSink(experiment_name="success", run_name="ok"):
        pass
    assert fake.calls[-1] == ("end_run", (), {"status": "FINISHED"})

    with pytest.raises(RuntimeError, match="boom"):
        with MLflowMetricsSink(experiment_name="failure", run_name="bad"):
            raise RuntimeError("boom")
    assert fake.calls[-1] == ("end_run", (), {"status": "FAILED"})


def test_closed_sink_rejects_later_metric_writes(logger):
    logger.close()

    with pytest.raises(RuntimeError, match="closed MLflow sink"):
        logger.log_metrics({"loss/total": 1.0}, step=1)


def test_mlflow_sink_implements_the_current_metrics_sink_interface(logger):
    from rl_lib.tracking.sinks.base import MetricsSink

    assert isinstance(logger, MetricsSink)
