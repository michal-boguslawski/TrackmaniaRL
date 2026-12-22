from pathlib import Path

import torch as T
from mlflow import MlflowClient

from rl_lib.checkpoints.base import CheckpointLoader


def load_state_dict(
    path: str | Path,
    map_location: T.device | str,
) -> dict[str, T.Tensor]:
    checkpoint = T.load(
        path,
        map_location=map_location,
        weights_only=True,
    )

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    if not isinstance(checkpoint, dict):
        raise TypeError(f"Invalid checkpoint format: {path}")

    return checkpoint


class LocalCheckpointLoader(CheckpointLoader):
    location = "local"

    def __init__(self, path: Path) -> None:
        self.path = path

    def read_state_dict(
        self,
        map_location: T.device | str = "cpu",
    ) -> dict[str, T.Tensor]:
        return load_state_dict(self.path, map_location)


class MlflowCheckpointLoader(CheckpointLoader):
    location = "mlflow"

    def __init__(
        self,
        client: MlflowClient,
        run_id: str,
        artifact_path: str,
    ) -> None:
        self.client = client
        self.run_id = run_id
        self.artifact_path = artifact_path

    def read_state_dict(
        self,
        map_location: T.device | str = "cpu",
    ) -> dict[str, T.Tensor]:
        local_path = self.client.download_artifacts(
            run_id=self.run_id,
            path=self.artifact_path,
        )

        return load_state_dict(local_path, map_location)


if __name__ == "__main__":
    loader = LocalCheckpointLoader(
        Path(
            "C:\\Users\\bogus\\Desktop\\Projects\\TrackmaniaRL\\logs\\CarRacing-v3\\ppo\\DESKTOP-MD5QJO4-20261209T211548Z-6391b8\\artifacts\\checkpoints\\step_0.pt"
        )
    )
    state_dict = loader.read_state_dict("cpu")
    print(state_dict.keys())
