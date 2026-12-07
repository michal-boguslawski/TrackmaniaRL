from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol, Any, ClassVar
from pathlib import Path

from torch import nn
import torch as T

from rl_lib.run_config import RunConfig


@dataclass(frozen=True)
class RunRef:
    run_id: str          # mlflow run id | "<algorithm>/<session>" for local
    run_name: str
    experiment_name: str
    unique_prefix: str
    start_time: int      # MLflow start_time | artifacts-dir mtime

class CheckpointLoader(ABC):
    """One checkpoint, identified by location, applicable to any compatible network."""

    location: str  # used in error messages; orchestrator logs it once

    @abstractmethod
    def read_state_dict(self, map_location: T.device | str) -> dict[str, T.Tensor]:
        """Fetch + normalize: pickled module → .state_dict(), unwrap
        {"state_dict": ...}, strip "_orig_mod." prefixes."""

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
    def list_checkpoints(self, ref: RunRef) -> list[int]: ...

    @abstractmethod
    def checkpoint_loader(self, ref: RunRef, checkpoint_step: int | None = None) -> CheckpointLoader: ...

    def resolve_run(self, experiment_name: str, identifier: str | None = None,
                    input_fn: Callable[[str], str] | None = None) -> RunRef:
        """Concrete: discover → unique-prefix match → prompt if None."""
