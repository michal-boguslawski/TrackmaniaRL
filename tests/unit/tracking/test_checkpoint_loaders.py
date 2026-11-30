"""Tests for local and MLflow checkpoint loading."""

from types import SimpleNamespace

import pytest
import torch as T

from rl_lib.checkpoint_loaders import LocalCheckpointLoader, MLflowCheckpointLoader


def _linear() -> T.nn.Linear:
    return T.nn.Linear(3, 2)


def test_local_loader_restores_state_dict_and_accepts_compiled_prefix(tmp_path):
    source = _linear()
    expected = {key: value.clone() for key, value in source.state_dict().items()}
    target = _linear()
    path = tmp_path / "checkpoint.pt"
    T.save({f"_orig_mod.{key}": value for key, value in expected.items()}, path)

    assert LocalCheckpointLoader(path).load(target, "cpu") is target
    for key, value in target.state_dict().items():
        T.testing.assert_close(value, expected[key])


def test_local_loader_accepts_a_serialized_model(tmp_path):
    source = _linear()
    target = _linear()
    path = tmp_path / "model.pt"
    T.save(source, path)

    LocalCheckpointLoader(path).load(target, "cpu")

    for key, value in target.state_dict().items():
        T.testing.assert_close(value, source.state_dict()[key])


def test_local_loader_rejects_incompatible_state_dict(tmp_path):
    path = tmp_path / "bad.pt"
    T.save(T.nn.Linear(4, 2).state_dict(), path)

    with pytest.raises(RuntimeError):
        LocalCheckpointLoader(path).load(_linear(), "cpu")


def test_mlflow_loader_loads_final_model(monkeypatch):
    source = _linear()
    expected = {key: value.clone() for key, value in source.state_dict().items()}
    calls = {}
    fake_mlflow = SimpleNamespace(
        pytorch=SimpleNamespace(
            load_model=lambda uri, map_location: calls.update(
                uri=uri, map_location=map_location
            ) or SimpleNamespace(_orig_mod=source),
        ),
    )
    monkeypatch.setattr("rl_lib.checkpoint_loaders.mlflow", fake_mlflow)
    target = _linear()

    assert MLflowCheckpointLoader("runs:/run-123/final_model").load(target, "cpu") is target
    assert calls == {"uri": "runs:/run-123/final_model", "map_location": "cpu"}
    for key, value in target.state_dict().items():
        T.testing.assert_close(value, expected[key])


def test_mlflow_loader_downloads_selected_state_dict(monkeypatch, tmp_path):
    source = _linear()
    expected = {key: value.clone() for key, value in source.state_dict().items()}
    checkpoint_path = tmp_path / "checkpoint.pth"
    T.save({"state_dict": expected}, checkpoint_path)
    calls = {}
    fake_mlflow = SimpleNamespace(
        artifacts=SimpleNamespace(
            download_artifacts=lambda **kwargs: calls.update(kwargs)
            or str(checkpoint_path),
        ),
        pytorch=SimpleNamespace(
            load_model=lambda *args, **kwargs: pytest.fail("must load state-dict artifact"),
        ),
    )
    monkeypatch.setattr("rl_lib.checkpoint_loaders.mlflow", fake_mlflow)
    target = _linear()

    MLflowCheckpointLoader("run-123", checkpoint_step=500).load(target, "cpu")

    assert calls == {
        "run_id": "run-123",
        "artifact_path": "checkpoints/step_0000500/state_dict.pth",
    }
    for key, value in target.state_dict().items():
        T.testing.assert_close(value, expected[key])
