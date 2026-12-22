from rl_lib.checkpoints.base import CheckpointSource
from rl_lib.checkpoints.mlflow_source import MlflowCheckpointSource

SOURCE_REGISTRY: dict[str, type[CheckpointSource]] = {
    "mlflow": MlflowCheckpointSource,
}
