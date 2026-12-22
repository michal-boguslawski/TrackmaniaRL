"""Configuration schema for tracking backends and metric verbosity."""

from typing import Literal

from pydantic import Field

from rl_lib.config_base import StrictModel
from rl_lib.tracking.config.async_io import AsyncIOSettings
from rl_lib.tracking.config.callbacks import CallbackSettings


class TrackingSettings(StrictModel):
    """Which scalars reach the tracking backends.

    Attributes:
        console: Enable the console metrics logger.
        mlflow: Enable the MLflow tracking backend.
        experiment_name: MLflow experiment (defaults to the environment id).
        run_name: MLflow run name (defaults to "<run name>/<session id>").
        log_system_metrics: Let MLflow sample host metrics; only honoured at
            ``verbosity`` 2, since system metrics are diagnostics.
        verbosity: Metric detail level: 0 logs no metrics, 1 logs only the
            core training losses, 2 logs every metric.
        async_io: Queue settings for asynchronous tracking writes.
    """

    console: bool = True
    mlflow: bool = True
    mlflow_tracking_uri: str | None = None
    experiment_name: str | None = None
    run_name: str | None = None
    log_system_metrics: bool = True
    verbosity: Literal[0, 1, 2] = Field(
        default=2,
        description="Metric detail: 0 none, 1 core training losses only, 2 everything.",
    )
    callbacks: list[CallbackSettings] = Field(default_factory=list)
    async_io: AsyncIOSettings = Field(
        default_factory=AsyncIOSettings,
        description="Queue settings for asynchronous tracking writes.",
    )
