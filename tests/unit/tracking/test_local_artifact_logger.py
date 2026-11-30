"""Tests for the current local metrics and artifact sink."""

import json
from pathlib import Path

import torch as T
import yaml

from rl_lib.paths import RunPaths
from rl_lib.tracking.sinks.local_sink import LocalMetricsSink


def _sink(root: Path) -> LocalMetricsSink:
    paths = RunPaths(root, "run-id", "experiment", "ppo")
    return LocalMetricsSink(paths)


def test_local_sink_persists_model_state_and_config_artifacts(tmp_path):
    sink = _sink(tmp_path)
    model = T.nn.Linear(2, 1)
    expected_state = {key: value.clone() for key, value in model.state_dict().items()}

    sink.log_state_dict(model.state_dict(), artifact_path="checkpoints/step_20/state_dict")
    sink.log_model(model, artifact_path="models/final")
    sink.log_config({"run": {"seed": 7}})

    artifact_root = tmp_path / "experiment" / "ppo" / "run-id" / "artifacts"
    state = T.load(
        artifact_root / "checkpoints/step_20/state_dict.pt",
        weights_only=True,
    )
    model_copy = T.load(artifact_root / "models/final.pt", weights_only=False)
    for key, value in state.items():
        T.testing.assert_close(value, expected_state[key])
    assert isinstance(model_copy, T.nn.Linear)
    assert yaml.safe_load((artifact_root / "config/run_config.yaml").read_text()) == {
        "run": {"seed": 7}
    }


def test_local_sink_persists_evaluation_summary_as_json(tmp_path):
    sink = _sink(tmp_path)
    result = {
        "episodes": [{"reward": 3.5, "length": 12}],
        "summary": {"evaluation/final/reward_mean": 3.5},
    }

    sink.log_evaluation(result, artifact_path="evaluation/final_results.json")

    path = tmp_path / "experiment" / "ppo" / "run-id" / "artifacts" / "evaluation/final_results.json"
    assert json.loads(path.read_text()) == result
