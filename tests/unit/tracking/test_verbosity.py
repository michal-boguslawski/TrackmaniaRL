"""Tests for metric filtering at the configured verbosity level."""

import pytest

from rl_lib.tracking.sinks.base import MetricsSink
from rl_lib.tracking.verbosity import (
    Verbosity,
    VerbosityMetricsSink,
    as_verbosity,
    filter_loggers,
    filter_metrics,
    is_core_loss,
)

CORE_LOSSES = {
    "loss/total": 1.0,
    "loss/policy": 0.5,
    "loss/value": 0.25,
    "loss/entropy": 2.0,
}
DIAGNOSTICS = {
    "metrics/approx_kl": 0.01,
    "grad_norm/actor": 1.5,
    "rollout/returns": 12.0,
}


class _RecordingSink(MetricsSink):
    def __init__(self):
        self.metrics = []
        self.parameters = []
        self.configs = []
        self.evaluations = []
        self.models = []
        self.state_dicts = []
        self.artifacts = []

    def log_metrics(self, metrics, step=None):
        self.metrics.append((dict(metrics), step))

    def log_parameters(self, parameters):
        self.parameters.append(parameters)

    def log_config(self, config, artifact_path="config/run_config.yaml"):
        self.configs.append((config, artifact_path))

    def log_evaluation(
        self, episodes, summary, step, scope, config_artifact="config/run_config.yaml"
    ):
        self.evaluations.append((episodes, summary, step, scope, config_artifact))

    def log_model(self, model, artifact_path="model", registered_model_name=None):
        self.models.append((model, artifact_path, registered_model_name))

    def log_state_dict(self, state_dict, artifact_path="checkpoints"):
        self.state_dicts.append((state_dict, artifact_path))

    def log_artifact(self, local_path, artifact_path=None):
        self.artifacts.append((local_path, artifact_path))


def test_verbosity_levels_and_coercion():
    assert [int(level) for level in Verbosity] == [0, 1, 2]
    assert [as_verbosity(value) for value in (0, 1, 2)] == list(Verbosity)
    assert as_verbosity(Verbosity.CORE) is Verbosity.CORE
    with pytest.raises(ValueError, match="verbosity must be one of"):
        as_verbosity(3)


def test_core_loss_predicate_matches_loss_namespace():
    assert is_core_loss("loss/total")
    assert is_core_loss("loss/critic")
    assert is_core_loss("policy")
    assert not is_core_loss("metrics/approx_kl")
    assert not is_core_loss("rollout/returns")


@pytest.mark.parametrize(
    ("verbosity", "expected"),
    [
        (Verbosity.NONE, {}),
        (Verbosity.CORE, CORE_LOSSES),
        (Verbosity.ALL, {**CORE_LOSSES, **DIAGNOSTICS}),
    ],
)
def test_filter_metrics_selects_by_verbosity(verbosity, expected):
    assert filter_metrics({**CORE_LOSSES, **DIAGNOSTICS}, verbosity) == expected


def test_filtering_returns_a_copy_and_rejects_unknown_levels():
    original = dict(CORE_LOSSES)
    selected = filter_metrics(original, Verbosity.ALL)
    selected["loss/total"] = 0
    assert original["loss/total"] == 1
    with pytest.raises(ValueError, match="verbosity must be one of"):
        filter_metrics({}, -1)


def test_verbosity_sink_filters_metrics_but_forwards_metadata():
    backend = _RecordingSink()
    sink = VerbosityMetricsSink(backend, Verbosity.CORE)

    sink.log_metrics({**CORE_LOSSES, **DIAGNOSTICS}, step=4)
    sink.log_parameters({"lr": 1e-4})
    sink.log_config({"run": {"seed": 1}})
    sink.log_evaluation(
        [{"reward": 3.0, "length": 2}],
        {"evaluation/reward_mean": 3.0},
        step=4,
        scope="periodic",
    )
    sink.log_model(object())
    sink.log_state_dict({"weight": 1})
    sink.log_artifact("video.mp4", "videos")

    assert backend.metrics == [(CORE_LOSSES, 4)]
    assert backend.parameters == [{"lr": 1e-4}]
    assert backend.configs == [({"run": {"seed": 1}}, "config/run_config.yaml")]
    assert backend.evaluations == [
        (
            [{"reward": 3.0, "length": 2}],
            {"evaluation/reward_mean": 3.0},
            4,
            "periodic",
            "config/run_config.yaml",
        )
    ]
    assert len(backend.models) == len(backend.state_dicts) == 1
    assert backend.artifacts == [("video.mp4", "videos")]


def test_none_verbosity_does_not_send_empty_metric_calls():
    backend = _RecordingSink()

    VerbosityMetricsSink(backend, Verbosity.NONE).log_metrics(
        {**CORE_LOSSES, **DIAGNOSTICS}, step=1
    )

    assert backend.metrics == []


def test_filter_loggers_wraps_only_when_filtering_is_needed():
    backend = _RecordingSink()

    assert filter_loggers([backend], Verbosity.ALL) == [backend]
    wrapped = filter_loggers([backend], Verbosity.CORE)
    assert isinstance(wrapped[0], VerbosityMetricsSink)
    assert filter_loggers(wrapped, Verbosity.NONE)[0] is wrapped[0]
