"""Tests for the working MLflow run discovery and selection helpers.

The configured-model evaluation entry point is not exercised here: the current
module has its config/checkpoint/evaluator imports disabled, so its runtime
path cannot be tested without production changes.
"""

from types import SimpleNamespace

import pytest

from rl_lib.evaluation import MLflowModelRef, select_mlflow_run
from rl_lib.evaluation import mlflow_evaluation
from rl_lib.evaluation.mlflow_evaluation import (
    _run_id_from_identifier,
    _shortest_unique_prefixes,
    discover_mlflow_models,
)


def test_shortest_unique_prefixes_cover_duplicate_prefixes():
    assert _shortest_unique_prefixes(["abc111", "abd222", "bbb333"]) == {
        "abc111": "abc",
        "abd222": "abd",
        "bbb333": "b",
    }


def test_run_identifier_accepts_full_ids_and_model_uris():
    assert _run_id_from_identifier("run-123") == "run-123"
    assert _run_id_from_identifier("runs:/run-123/final_model") == "run-123"
    with pytest.raises(ValueError, match="cannot be empty"):
        _run_id_from_identifier(" ")


def test_discovery_uses_logged_model_registry_and_sorts_newest_first(monkeypatch):
    runs = [
        SimpleNamespace(
            info=SimpleNamespace(run_id="abc111", start_time=10),
            data=SimpleNamespace(tags={"mlflow.runName": "older"}),
        ),
        SimpleNamespace(
            info=SimpleNamespace(run_id="abd222", start_time=20),
            data=SimpleNamespace(tags={"mlflow.runName": "newer"}),
        ),
    ]

    class Client:
        def get_experiment_by_name(self, name):
            return SimpleNamespace(experiment_id="exp-id")

        def search_runs(self, experiment_ids):
            assert experiment_ids == ["exp-id"]
            return runs

        def search_logged_models(self, *, experiment_ids, filter_string):
            assert experiment_ids == ["exp-id"]
            assert filter_string == "name = 'final_model'"
            return [
                SimpleNamespace(name="final_model", source_run_id="abc111", status="READY"),
                SimpleNamespace(name="final_model", source_run_id="abd222", status="READY"),
            ]

    monkeypatch.setattr(mlflow_evaluation, "FINAL_MODEL_ARTIFACT", "final_model", raising=False)
    monkeypatch.setattr(mlflow_evaluation, "MlflowClient", Client)

    models = discover_mlflow_models("CarRacing-v3")

    assert [(model.run_id, model.run_name) for model in models] == [
        ("abd222", "newer"),
        ("abc111", "older"),
    ]
    assert models[0].unique_prefix == "abd"


def test_discovery_skips_failed_logged_models(monkeypatch):
    runs = [
        SimpleNamespace(
            info=SimpleNamespace(run_id="failed", start_time=10),
            data=SimpleNamespace(tags={}),
        )
    ]

    class Client:
        def get_experiment_by_name(self, name):
            return SimpleNamespace(experiment_id="exp-id")

        def search_runs(self, experiment_ids):
            return runs

        def search_logged_models(self, **kwargs):
            return [
                SimpleNamespace(source_run_id="failed", status="FAILED"),
            ]

        def list_artifacts(self, run_id):
            return []

    monkeypatch.setattr(mlflow_evaluation, "FINAL_MODEL_ARTIFACT", "final_model", raising=False)
    monkeypatch.setattr(mlflow_evaluation, "MlflowClient", Client)

    assert discover_mlflow_models("experiment") == []


def test_select_mlflow_run_resolves_prefix_uri_and_ambiguity(monkeypatch):
    models = [
        MLflowModelRef("abc111", "first", "exp", "abca", 2),
        MLflowModelRef("abd222", "second", "exp", "abd", 1),
    ]
    monkeypatch.setattr(mlflow_evaluation, "discover_mlflow_models", lambda _: models)

    assert select_mlflow_run("exp", identifier="runs:/abc111/final_model") == models[0]
    assert select_mlflow_run("exp", input_fn=lambda prompt: "abd") == models[1]
    with pytest.raises(ValueError, match="ambiguous"):
        select_mlflow_run("exp", identifier="a")
    with pytest.raises(ValueError, match="matches prefix"):
        select_mlflow_run("exp", identifier="missing")
