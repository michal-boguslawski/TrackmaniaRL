"""Bounded background writer for model and file artifacts."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from logging import getLogger
from typing import Any

from rl_lib.tracking.sinks.async_worker import AsyncWorkQueue
from rl_lib.tracking.sinks.base import MetricsSink
from rl_lib.tracking.snapshots import snapshot_state_dict

_HEALTH_LOG_INTERVAL_SECONDS = 60.0
logger = getLogger(__name__)


class _ArtifactKind(StrEnum):
    """Kinds of artifact operations accepted by the background writer."""

    STATE_DICT = "state_dict"
    ARTIFACT = "artifact"
    EVALUATION = "evaluation"


@dataclass(frozen=True, slots=True)
class _ArtifactRecord:
    """Owned payload for one queued artifact operation."""

    kind: _ArtifactKind
    payload: Any
    artifact_path: str | None


class AsyncArtifactsSink(MetricsSink):
    """Queue potentially slow artifact writes independently of scalar metrics.

    State dictionaries are copied to CPU before enqueueing. Metrics and other
    short operations pass through to the wrapped sink, while model logging
    remains synchronous because it occurs once at rollout end.

    Attributes:
        inner (MetricsSink): Wrapped sink receiving artifact writes and metrics.
        sync (bool): Whether artifact writes run inline for debugging.
    """

    def __init__(
        self,
        inner: MetricsSink,
        maxsize: int = 16,
        sync: bool = False,
        block_timeout: float = 5.0,
    ) -> None:
        """Initialize the artifact queue.

        Args:
            inner: Sink receiving queued artifact writes and forwarded methods.
            maxsize: Maximum number of waiting artifact records.
            sync: Write artifacts inline rather than using a worker thread.
            block_timeout: Maximum queue-full wait before rejecting an artifact.

        Raises:
            ValueError: If queue size or timeout is invalid.
        """
        self.inner = inner
        self.sync = sync
        self._work_queue: AsyncWorkQueue[_ArtifactRecord] = AsyncWorkQueue(
            self._write,
            maxsize=maxsize,
            sync=sync,
            health_label="async artifact sink",
            sink_name=type(inner).__name__,
            health_interval=lambda: _HEALTH_LOG_INTERVAL_SECONDS,
            health_logger=logger,
            full_policy="block",
            block_timeout=block_timeout,
            failure_message=lambda record: (
                f"Async artifact write failed ({record.kind})"
            ),
        )

    @property
    def enqueued(self) -> int:
        """Return the number of artifact records accepted for writing."""
        return self._work_queue.enqueued

    @property
    def written(self) -> int:
        """Return the number of artifact records successfully written."""
        return self._work_queue.written

    @property
    def dropped(self) -> int:
        """Return the number of records rejected after queue backpressure."""
        return self._work_queue.dropped

    @property
    def failures(self) -> int:
        """Return the number of artifact writes that failed."""
        return self._work_queue.failures

    @property
    def queue_depth(self) -> int:
        """Return the number of artifact records waiting for the worker."""
        return self._work_queue.queue_depth

    @property
    def max_queue_depth(self) -> int:
        """Return the maximum number of waiting artifact records observed."""
        return self._work_queue.max_queue_depth

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Forward scalar metrics to the independent metric queue."""
        self._forward("log_metrics", metrics, step=step)

    def log_parameters(self, parameters: dict[str, Any]) -> None:
        """Forward parameter logging synchronously."""
        self._forward("log_parameters", parameters)

    def log_config(
        self, config: dict[str, Any], artifact_path: str | None = None
    ) -> None:
        """Forward configuration logging synchronously."""
        if artifact_path is None:
            self._forward("log_config", config)
        else:
            self._forward("log_config", config, artifact_path=artifact_path)

    def log_model(
        self,
        model: Any,
        artifact_path: str | None = None,
        registered_model_name: str | None = None,
    ) -> None:
        """Forward full-model logging synchronously."""
        kwargs = {"registered_model_name": registered_model_name}
        if artifact_path is not None:
            kwargs["artifact_path"] = artifact_path
        self._forward("log_model", model, **kwargs)

    def log_state_dict(
        self, state_dict: dict[str, Any], artifact_path: str | None = None
    ) -> None:
        """Snapshot a state dictionary and enqueue it for artifact writing."""
        record = _ArtifactRecord(
            kind=_ArtifactKind.STATE_DICT,
            payload=snapshot_state_dict(state_dict),
            artifact_path=artifact_path,
        )
        self._work_queue.submit(record)

    def log_artifact(
        self, local_path: str, artifact_path: str | None = None
    ) -> None:
        """Enqueue a local file for artifact upload.

        The caller must keep the file available and unchanged until this sink
        drains; uploads happen on the artifact worker thread.
        """
        self._work_queue.submit(
            _ArtifactRecord(_ArtifactKind.ARTIFACT, local_path, artifact_path)
        )

    def log_evaluation(
        self,
        results: dict[str, float | dict[str, float] | list[dict[str, float]]],
        artifact_path: str | None = None,
    ) -> None:
        """Copy and enqueue evaluation results for artifact writing."""
        self._work_queue.submit(
            _ArtifactRecord(
                _ArtifactKind.EVALUATION, deepcopy(results), artifact_path
            )
        )

    def _write(self, record: _ArtifactRecord) -> None:
        """Dispatch one artifact record to the wrapped sink."""
        if record.kind is _ArtifactKind.STATE_DICT:
            if record.artifact_path is None:
                self.inner.log_state_dict(record.payload)
            else:
                self.inner.log_state_dict(
                    record.payload, artifact_path=record.artifact_path
                )
        elif record.kind is _ArtifactKind.ARTIFACT:
            self.inner.log_artifact(record.payload, artifact_path=record.artifact_path)
        elif record.kind is _ArtifactKind.EVALUATION:
            if record.artifact_path is None:
                self.inner.log_evaluation(record.payload)
            else:
                self.inner.log_evaluation(
                    record.payload, artifact_path=record.artifact_path
                )
        else:
            raise ValueError(f"Unsupported artifact operation: {record.kind!r}")

    def _forward(self, method: str, *args: Any, **kwargs: Any) -> None:
        """Forward a short operation while coordinating with shutdown."""
        self._work_queue.call_inline(
            lambda: getattr(self.inner, method)(*args, **kwargs)
        )

    def close(self, status: str = "FINISHED") -> None:
        """Drain artifact writes before closing the wrapped sink.

        Args:
            status: Final run status passed to the wrapped sink.
        """
        if self._work_queue.close():
            self.inner.close(status=status)
