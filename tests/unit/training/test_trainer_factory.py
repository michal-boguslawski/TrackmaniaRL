"""Tests for trainer registration and dynamic trainer construction."""

import sys
from pkgutil import ModuleInfo

import pytest

from rl_lib.tracking.verbosity import Verbosity
from rl_lib.training import factory
from rl_lib.training.ppo.trainer import PPOTrainer
from rl_lib.training.ppo.config.trainer import PPOTrainerSettings


def _config() -> PPOTrainerSettings:
    return PPOTrainerSettings(
        optimization={"minibatch_size": 2, "epochs": 1},
        rollout={"steps_per_env": 4},
    )


def _isolate_registry(monkeypatch, registry):
    monkeypatch.setattr(factory, "_TRAINER_REGISTRY", registry)
    monkeypatch.setattr(factory, "_algorithms_discovered", True)


def test_ppo_registers_when_its_package_is_imported():
    import rl_lib.training.ppo  # noqa: F401

    assert factory._TRAINER_REGISTRY["ppo"] is PPOTrainer


def test_create_trainer_builds_ppo_from_current_module_and_settings(
    modules, monkeypatch
):
    monkeypatch.setattr(factory, "_algorithms_discovered", True)

    trainer = factory.create_trainer(
        "ppo", modules=modules, config=_config(), total_steps=100
    )

    assert isinstance(trainer, PPOTrainer)


def test_create_trainer_forwards_verbosity_to_ppo(modules, monkeypatch):
    monkeypatch.setattr(factory, "_algorithms_discovered", True)

    trainer = factory.create_trainer(
        "ppo", modules=modules, config=_config(), total_steps=100, verbosity=1
    )

    assert trainer._verbosity == Verbosity.CORE


def test_create_trainer_builds_a_registered_trainer(monkeypatch):
    class FakeTrainer:
        def __init__(self, label):
            self.label = label

    _isolate_registry(monkeypatch, {})
    factory.register_trainer("fake", FakeTrainer)

    trainer = factory.create_trainer("FAKE", label="selected")

    assert isinstance(trainer, FakeTrainer)
    assert trainer.label == "selected"


def test_create_trainer_rejects_an_unregistered_algorithm(monkeypatch):
    _isolate_registry(monkeypatch, {})

    with pytest.raises(ValueError, match="unknown training algorithm 'sac'"):
        factory.create_trainer("sac")


def test_register_trainer_rejects_duplicate_and_empty_names(monkeypatch):
    _isolate_registry(monkeypatch, {"ppo": object})

    with pytest.raises(ValueError, match="already registered"):
        factory.register_trainer("PPO", object)
    with pytest.raises(ValueError, match="cannot be empty"):
        factory.register_trainer("  ", object)


def test_create_trainer_discovers_algorithm_packages(tmp_path, monkeypatch):
    package = tmp_path / "discovered_algorithm"
    package.mkdir()
    (package / "__init__.py").write_text(
        "from rl_lib.training.factory import register_trainer\n"
        "class DiscoveredTrainer: pass\n"
        "register_trainer('discovered', DiscoveredTrainer)\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(factory, "_TRAINER_REGISTRY", {})
    monkeypatch.setattr(factory, "_algorithms_discovered", False)
    monkeypatch.setattr(
        factory,
        "iter_modules",
        lambda path, prefix: [ModuleInfo(None, "discovered_algorithm", True)],
    )

    try:
        trainer = factory.create_trainer("discovered")
    finally:
        sys.modules.pop("discovered_algorithm", None)

    assert type(trainer).__name__ == "DiscoveredTrainer"
