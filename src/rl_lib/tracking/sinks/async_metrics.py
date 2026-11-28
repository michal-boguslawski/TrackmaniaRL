"""Bounded background writer for scalar metric records."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from logging import getLogger
from threading import Lock
from time import time_ns
from typing import Any

from rl_lib.tracking.sinks.async_worker import AsyncWorkQueue
from rl_lib.tracking.sinks.base import MetricsSink

_HEALTH_LOG_INTERVAL_SECONDS = 60.0
logger = getLogger(__name__)

MetricWriter = Callable[[dict[str, float], int | None, int], None]


@dataclass(frozen=True, slots=True)
class _MetricRecord:
    """Immutable scalar metric payload transferred to the writer thread."""

    values: tuple[tuple[str, float], ...]
    step: int | None
    timestamp_ms: int


class AsyncMetricsSink(MetricsSink):
    """Decorate a metrics sink with a bounded FIFO metric-writer thread.

    Only ``log_metrics`` is asynchronous. Parameters and artifacts continue to
    use the wrapped sink synchronously. Metric values are copied into immutable
    Python-scalar records before they cross the thread boundary.

    Attributes:
        inner (MetricsSink): Wrapped backend receiving metrics and other calls.
        sync (bool): Whether metric writes run inline for debugging.
    """

    def __init__(
        self,
        inner: MetricsSink,
        writer: MetricWriter,
        maxsize: int = 1024,
        sync: bool = False,
    ) -> None:
        """Initialize the queued sink and start its writer thread if enabled.

        Args:
            inner: Sink used for synchronous non-metric operations and shutdown.
            writer: Function accepting metrics, step, and enqueue timestamp in
                milliseconds.
            maxsize: Maximum number of waiting records before new records are
                dropped. Must be positive.
            sync: Write metrics inline instead of starting a worker thread.

        Raises:
            ValueError: If ``maxsize`` is not positive.
        """
        self.inner = inner
        self._writer = writer
        self.sync = sync
        self._forward_lock = Lock()
        self._work_queue: AsyncWorkQueue[_MetricRecord] = AsyncWorkQueue(
            self._write,
            maxsize=maxsize,
            sync=sync,
            health_label="async metric sink",
            sink_name=type(inner).__name__,
            health_interval=lambda: _HEALTH_LOG_INTERVAL_SECONDS,
            health_logger=logger,
            full_policy="drop",
            failure_message=lambda record: (
                f"Async metric write failed at step {record.step}"
            ),
        )

    @property
    def enqueued(self) -> int:
        """Return the number of metric records accepted for writing."""
        return self._work_queue.enqueued

    @property
    def dropped(self) -> int:
        """Return the number of records rejected because the queue was full."""
        return self._work_queue.dropped

    @property
    def written(self) -> int:
        """Return the number of metric records successfully written."""
        return self._work_queue.written

    @property
    def failures(self) -> int:
        """Return the number of metric writes that failed."""
        return self._work_queue.failures

    @property
    def max_queue_depth(self) -> int:
        """Return the largest observed number of waiting metric records."""
        return self._work_queue.max_queue_depth

    @property
    def queue_depth(self) -> int:
        """Return the number of metric records waiting for the worker."""
        return self._work_queue.queue_depth

    def log_metrics(
        self, metrics: dict[str, float], step: int | None = None
    ) -> None:
        """Write metrics inline or enqueue a copied scalar record.

        If the bounded queue is full, the newest record is dropped and counted;
        the producer does not wait for the writer.

        Args:
            metrics: Metric names mapped to plain scalar values.
            step: Training step associated with the record.

        Raises:
            RuntimeError: If the sink has been closed.
        """
        if not metrics:
            self._work_queue.ensure_open()
            return

        self._work_queue.submit(
            _MetricRecord(
                values=tuple(metrics.items()),
                step=step,
                timestamp_ms=time_ns() // 1_000_000,
            )
        )

    def _write(self, record: _MetricRecord) -> None:
        """Pass an isolated dictionary copy to the configured writer."""
        self._writer(dict(record.values), record.step, record.timestamp_ms)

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
            self._forward("log_config", config, artifact_path)

    def log_evaluation(
        self,
        results: dict[str, float | dict[str, float] | list[dict[str, float]]],
        artifact_path: str | None = None,
    ) -> None:
        """Forward evaluation logging synchronously."""
        if artifact_path is None:
            self._forward("log_evaluation", results)
        else:
            self._forward("log_evaluation", results, artifact_path=artifact_path)

    def log_model(
        self,
        model: Any,
        artifact_path: str | None = None,
        registered_model_name: str | None = None,
    ) -> None:
        """Forward model logging synchronously."""
        kwargs = {"registered_model_name": registered_model_name}
        if artifact_path is not None:
            kwargs["artifact_path"] = artifact_path
        self._forward("log_model", model, **kwargs)

    def log_state_dict(
        self, state_dict: dict[str, Any], artifact_path: str | None = None
    ) -> None:
        """Forward state-dict logging synchronously."""
        if artifact_path is None:
            self._forward("log_state_dict", state_dict)
        else:
            self._forward("log_state_dict", state_dict, artifact_path=artifact_path)

    def log_artifact(
        self, local_path: str, artifact_path: str | None = None
    ) -> None:
        """Forward artifact logging synchronously."""
        self._forward("log_artifact", local_path, artifact_path=artifact_path)

    def _forward(self, method: str, *args: Any, **kwargs: Any) -> None:
        """Forward a non-metric operation to the wrapped sink."""
        with self._forward_lock:
            self._work_queue.ensure_open()
            getattr(self.inner, method)(*args, **kwargs)

    def close(self, status: str = "FINISHED") -> None:
        """Drain queued metrics, stop the worker, then close the wrapped sink.

        Shutdown is idempotent. Worker failures are logged and counted but do
        not prevent the remaining records from draining or the wrapped sink
        from closing.

        Args:
            status: Final run status passed to the wrapped sink.
        """
        if self._work_queue.close():
            with self._forward_lock:
                self.inner.close(status=status)


def forward_metric_writer(inner: MetricsSink) -> MetricWriter:
    """Create a worker-compatible writer that delegates to ``inner``."""
    return lambda metrics, step, _timestamp_ms: inner.log_metrics(metrics, step)
