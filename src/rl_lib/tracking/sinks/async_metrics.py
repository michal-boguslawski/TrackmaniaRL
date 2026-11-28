"""Bounded background writer for scalar metric records."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from logging import getLogger
from queue import Empty, Full, Queue
from threading import Lock, RLock, Thread
from time import monotonic, time_ns
from typing import Any

from rl_lib.tracking.sinks.base import MetricsSink

logger = getLogger(__name__)
_HEALTH_LOG_INTERVAL_SECONDS = 60.0

MetricWriter = Callable[[dict[str, float], int | None, int], None]


@dataclass(frozen=True, slots=True)
class _MetricRecord:
    """Immutable scalar metric payload transferred to the writer thread."""

    values: tuple[tuple[str, float], ...]
    step: int | None
    timestamp_ms: int


_STOP = object()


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
        if maxsize <= 0:
            raise ValueError("maxsize must be positive")

        self.inner = inner
        self._writer = writer
        self.sync = sync
        self._queue: Queue[_MetricRecord | object] = Queue(maxsize=maxsize)
        self._state_lock = RLock()
        self._close_lock = Lock()
        self._closed = False
        self._enqueued = 0
        self._written = 0
        self._dropped = 0
        self._failures = 0
        self._queued_count = 0
        self._max_queue_depth = 0
        self._thread: Thread | None = None

        if not sync:
            self._thread = Thread(
                target=self._run,
                name=f"{type(inner).__name__}-metrics-writer",
                daemon=True,
            )
            self._thread.start()

    @property
    def enqueued(self) -> int:
        """Return the number of metric records accepted for writing."""
        with self._state_lock:
            return self._enqueued

    @property
    def dropped(self) -> int:
        """Return the number of records rejected because the queue was full."""
        with self._state_lock:
            return self._dropped

    @property
    def written(self) -> int:
        """Return the number of metric records successfully written."""
        with self._state_lock:
            return self._written

    @property
    def failures(self) -> int:
        """Return the number of metric writes that failed."""
        with self._state_lock:
            return self._failures

    @property
    def max_queue_depth(self) -> int:
        """Return the largest observed number of waiting metric records."""
        with self._state_lock:
            return self._max_queue_depth

    @property
    def queue_depth(self) -> int:
        """Return the number of metric records waiting for the worker."""
        with self._state_lock:
            return self._queued_count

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
            with self._state_lock:
                self._ensure_open()
            return

        record = _MetricRecord(
            values=tuple(metrics.items()),
            step=step,
            timestamp_ms=time_ns() // 1_000_000,
        )

        if self.sync:
            with self._state_lock:
                self._ensure_open()
                self._enqueued += 1
                try:
                    self._write(record)
                except BaseException:
                    self._failures += 1
                    raise
                else:
                    self._written += 1
            return

        should_warn = False
        with self._state_lock:
            self._ensure_open()
            try:
                self._queue.put_nowait(record)
            except Full:
                self._dropped += 1
                should_warn = self._dropped == 1 or (
                    self._dropped & (self._dropped - 1)
                ) == 0
            else:
                self._enqueued += 1
                self._queued_count += 1
                self._max_queue_depth = max(
                    self._max_queue_depth, self._queued_count
                )

        if should_warn:
            logger.warning(
                "Async metric queue is full; dropped newest record "
                "(total_dropped=%d)",
                self.dropped,
            )

    def _ensure_open(self) -> None:
        """Reject operations after shutdown begins."""
        if self._closed:
            raise RuntimeError("Cannot log through a closed async metrics sink.")

    def _write(self, record: _MetricRecord) -> None:
        """Pass an isolated dictionary copy to the configured writer."""
        self._writer(dict(record.values), record.step, record.timestamp_ms)

    def _run(self) -> None:
        """Consume metric records in FIFO order until the stop marker arrives."""
        next_health_log = monotonic() + _HEALTH_LOG_INTERVAL_SECONDS
        while True:
            try:
                item = self._queue.get(
                    timeout=max(0.0, next_health_log - monotonic())
                )
            except Empty:
                self._log_health()
                next_health_log = monotonic() + _HEALTH_LOG_INTERVAL_SECONDS
                continue

            try:
                if item is _STOP:
                    return
                if not isinstance(item, _MetricRecord):
                    raise TypeError(f"Unexpected async metric queue item: {item!r}")

                with self._state_lock:
                    self._queued_count -= 1

                try:
                    self._write(item)
                except BaseException:
                    with self._state_lock:
                        self._failures += 1
                    logger.exception(
                        "Async metric write failed at step %s; "
                        "the writer will continue",
                        item.step,
                    )
                else:
                    with self._state_lock:
                        self._written += 1

                if monotonic() >= next_health_log:
                    self._log_health()
                    next_health_log = monotonic() + _HEALTH_LOG_INTERVAL_SECONDS
            finally:
                self._queue.task_done()

    def _log_health(self) -> None:
        """Log a snapshot of the sink's queue and write counters."""
        with self._state_lock:
            written = self._written
            enqueued = self._enqueued
            queue_depth = self._queued_count
            dropped = self._dropped
            failures = self._failures
            worker_alive = self._thread is not None and self._thread.is_alive()

        logger.info(
            "Async metric sink health: sink=%s written=%d enqueued=%d "
            "queue_depth=%d dropped=%d failures=%d worker_alive=%s",
            type(self.inner).__name__,
            written,
            enqueued,
            queue_depth,
            dropped,
            failures,
            worker_alive,
        )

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
        with self._state_lock:
            self._ensure_open()
            getattr(self.inner, method)(*args, **kwargs)

    def close(self, status: str = "FINISHED") -> None:
        """Drain queued metrics, stop the worker, then close the wrapped sink.

        Shutdown is idempotent. Worker failures are logged and counted but do
        not prevent the remaining records from draining or the wrapped sink
        from closing.

        Args:
            status: Final run status passed to the wrapped sink.
        """
        with self._close_lock:
            with self._state_lock:
                if self._closed:
                    return
                self._closed = True

            if self._thread is not None:
                self._queue.put(_STOP)
                self._thread.join()

            self._log_health()
            self.inner.close(status=status)


def forward_metric_writer(inner: MetricsSink) -> MetricWriter:
    """Create a worker-compatible writer that delegates to ``inner``."""
    return lambda metrics, step, _timestamp_ms: inner.log_metrics(metrics, step)
