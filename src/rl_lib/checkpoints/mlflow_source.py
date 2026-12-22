from pathlib import Path

from mlflow import MlflowClient
from mlflow.entities import Experiment, Run

from rl_lib.checkpoints.base import (
    CheckpointLoader,
    CheckpointSource,
    CheckpointStep,
    RunRef,
)
from rl_lib.checkpoints.loaders import MlflowCheckpointLoader
from rl_lib.run_config import RunConfig
from rl_lib.serialization.yaml import YamlModelSerializer
from rl_lib.tracking.artifacts import step_artifact_path


def run_ref_from_mlflow_run(run: Run, experiment: Experiment) -> RunRef:
    return RunRef(
        run_id=run.info.run_id,
        run_name=run.info.run_name,
        experiment_name=experiment.name,
        start_time=run.info.start_time,
    )


class MlflowCheckpointSource(CheckpointSource):
    name = "mlflow"

    def __init__(self, tracking_uri: str | None = None) -> None:
        self.client = MlflowClient(tracking_uri=tracking_uri)
        self.config_serializer = YamlModelSerializer(RunConfig)

    def discover_runs(self, experiment_name: str) -> list[RunRef]:
        experiment = self.client.get_experiment_by_name(experiment_name)

        if experiment is None:
            raise ValueError(f"Experiment not found: {experiment_name}")

        runs = self.client.search_runs(experiment_ids=[experiment.experiment_id])

        ref_runs = [run_ref_from_mlflow_run(run, experiment) for run in runs]
        return [ref_run for ref_run in ref_runs if self.list_checkpoints(ref_run)]

    def load_run_config(self, ref: RunRef) -> RunConfig:
        local_path = self.client.download_artifacts(
            run_id=ref.run_id,
            path="config/run_config.yaml",
        )

        return self.config_serializer.load(Path(local_path))

    def list_checkpoints(self, ref: RunRef) -> list[CheckpointStep]:
        artifacts = self.client.list_artifacts(
            ref.run_id,
            path="checkpoints",
        )

        steps: list[CheckpointStep] = []

        for artifact in artifacts:
            if not artifact.is_dir:
                continue

            prefix = "checkpoints/step_"
            if not artifact.path.startswith(prefix):
                continue

            try:
                steps.append(int(artifact.path.removeprefix(prefix)))
            except ValueError:
                continue

        final_artifacts = self.client.list_artifacts(
            ref.run_id,
            path="final_state_dict",
        )

        if any(
            artifact.path == "final_state_dict/state_dict.pth"
            for artifact in final_artifacts
        ):
            steps.append("final")

        return sorted(
            steps,
            key=lambda step: (step == "final", step if isinstance(step, int) else 0),
        )

    def checkpoint_loader(
        self,
        ref: RunRef,
        checkpoint_step: CheckpointStep | None = None,
    ) -> CheckpointLoader:
        artifact_dir = (
            "final_state_dict"
            if checkpoint_step is None or checkpoint_step == "final"
            else step_artifact_path("checkpoints", checkpoint_step)
        )
        artifact_path = f"{artifact_dir}/state_dict.pth"
        return MlflowCheckpointLoader(
            client=self.client,
            run_id=ref.run_id,
            artifact_path=artifact_path,
        )


if __name__ == "__main__":
    source = MlflowCheckpointSource("http://localhost:5000")
    runs = source.discover_runs("CarRacing-v3")
    for run in runs:
        print(run)
    print(source.list_checkpoints(runs[2]))
    # print(
    #     source.checkpoint_loader(runs[2], checkpoint_step=100000)
    #     .read_state_dict("cpu")
    #     .keys()
    # )
