from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Literal

import torch as T
from torch import nn

from rl_lib.run_config import RunConfig

CheckpointStep = int | Literal["final"]


@dataclass(frozen=True)
class RunRef:
    run_id: str  # mlflow run id | "<algorithm>/<session>" for local
    run_name: str
    experiment_name: str
    start_time: int  # MLflow start_time | artifacts-dir mtime


class CheckpointLoader(ABC):
    """One checkpoint, identified by location, applicable to any compatible network."""

    location: str  # used in error messages; orchestrator logs it once

    @abstractmethod
    def read_state_dict(self, map_location: T.device | str) -> dict[str, T.Tensor]: ...

    def load(self, network: nn.Module, device: T.device | str) -> nn.Module:
        """Load state dict into network and return the updated network."""
        network.load_state_dict(
            self.read_state_dict(device),
            strict=True,
        )
        return network


class CheckpointSource(ABC):
    name: ClassVar[str]  # "mlflow" | "local"

    @abstractmethod
    def discover_runs(self, experiment_name: str) -> list[RunRef]: ...

    @abstractmethod
    def load_run_config(self, ref: RunRef) -> RunConfig: ...

    @abstractmethod
    def list_checkpoints(self, ref: RunRef) -> list[CheckpointStep]: ...

    @abstractmethod
    def checkpoint_loader(
        self, ref: RunRef, checkpoint_step: CheckpointStep | None = None
    ) -> CheckpointLoader: ...

    def resolve_run(
        self,
        experiment_name: str,
        run_name: str | None = None,
    ) -> RunRef:
        """Resolve a run reference from a source, experiment name, and optional run name.

        Args:
            experiment_name: Name of the experiment.
            run_name: Optional name of the run.
        Returns:
            RunRef instance.
        """
        runs = self.discover_runs(experiment_name)

        if not runs:
            raise ValueError(f"No runs found for experiment: {experiment_name}")

        if run_name is None:
            return max(runs, key=lambda run: run.start_time)

        for run in runs:
            if run.run_name == run_name:
                return run

        raise ValueError(
            f"Run '{run_name}' not found in experiment '{experiment_name}'. "
            f"Available runs: {[run.run_name for run in runs]}"
        )
