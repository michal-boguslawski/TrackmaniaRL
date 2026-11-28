"""Reusable bounded background work queue for tracking sinks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from logging import Logger, getLogger
from queue import Empty, Full, Queue
from threading import Condition, Event, Lock, RLock, Thread
from time import monotonic
from typing import TypeVar

logger = getLogger(__name__)

T_Record = TypeVar("T_Record")
_STOP = object()


@dataclass(slots=True)
class _QueuedRecord[T_Record]:
    """Record whose worker waits until queue counters are updated."""

    value: T_Record
    ready: Event


class AsyncWorkQueue[T_Record]:
    """Run bounded FIFO work on a background thread.

    The queue supports drop-newest and timed-backpressure policies. In
    synchronous mode, submitted work runs inline, which is useful for debugging.

    Attributes:
        sync (bool): Whether work runs inline on the submitting thread.
    """

    def __init__(
        self,
        consume: Callable[[T_Record], None],
        *,
        maxsize: int,
        sync: bool,
        health_label: str,
        sink_name: str,
        health_interval: Callable[[], float],
        health_logger: Logger = logger,
        full_policy: str = "drop",
        block_timeout: float = 5.0,
        failure_message: Callable[[T_Record], str] | None = None,
    ) -> None:
        """Initialize the queue and start its worker when asynchronous.

        Args:
            consume: Function that performs one queued operation.
            maxsize: Maximum number of waiting records.
            sync: Run work inline rather than creating a worker thread.
            health_label: Label included in periodic health messages.
            sink_name: Name identifying the wrapped sink.
            health_interval: Callable returning the health-log interval.
            full_policy: ``"drop"`` or ``"block"`` when the queue is full.
            block_timeout: Maximum time to wait for a slot with ``"block"``.

        Raises:
            ValueError: If the size, policy, or timeout is invalid.
        """
        if maxsize <= 0:
            raise ValueError("maxsize must be positive")
        if full_policy not in {"drop", "block"}:
            raise ValueError("full_policy must be 'drop' or 'block'")
        if block_timeout < 0:
            raise ValueError("block_timeout must not be negative")

        self.sync = sync
        self._consume = consume
        self._health_label = health_label
        self._sink_name = sink_name
        self._health_interval = health_interval
        self._logger = health_logger
        self._full_policy = full_policy
        self._block_timeout = block_timeout
        self._failure_message = failure_message or (
            lambda _record: f"{health_label} work item failed"
        )
        self._queue: Queue[_QueuedRecord[T_Record] | object] = Queue(maxsize=maxsize)
        self._state_lock = RLock()
        self._submission_condition = Condition(self._state_lock)
        self._close_lock = Lock()
        self._closed = False
        self._submissions = 0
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
                name=f"{sink_name}-{health_label.replace(' ', '-')}-writer",
                daemon=True,
            )
            self._thread.start()

    @property
    def enqueued(self) -> int:
        """Return the number of accepted records."""
        with self._state_lock:
            return self._enqueued

    @property
    def written(self) -> int:
        """Return the number of successfully consumed records."""
        with self._state_lock:
            return self._written

    @property
    def dropped(self) -> int:
        """Return the number of records rejected because the queue was full."""
        with self._state_lock:
            return self._dropped

    @property
    def failures(self) -> int:
        """Return the number of records whose consumer raised an exception."""
        with self._state_lock:
            return self._failures

    @property
    def queue_depth(self) -> int:
        """Return the number of records waiting for the worker."""
        with self._state_lock:
            return self._queued_count

    @property
    def max_queue_depth(self) -> int:
        """Return the largest observed number of waiting records."""
        with self._state_lock:
            return self._max_queue_depth

    def submit(self, record: T_Record) -> bool:
        """Consume inline or enqueue one record.

        Returns:
            Whether the record was accepted. A full queue returns ``False`` and
            increments ``dropped``; this is logged as a warning.

        Raises:
            RuntimeError: If the queue has started closing.
            BaseException: In synchronous mode, if the consumer fails.
        """
        if self.sync:
            with self._state_lock:
                self._ensure_open()
                self._enqueued += 1
                try:
                    self._consume(record)
                except BaseException:
                    self._failures += 1
                    raise
                else:
                    self._written += 1
            return True

        with self._submission_condition:
            self._ensure_open_locked()
            self._submissions += 1

        accepted = False
        queued_record = _QueuedRecord(record, Event())
        try:
            if self._full_policy == "block":
                self._queue.put(queued_record, timeout=self._block_timeout)
            else:
                self._queue.put_nowait(queued_record)
            accepted = True
        except Full:
            pass
        finally:
            with self._submission_condition:
                if accepted:
                    self._enqueued += 1
                    self._queued_count += 1
                    self._max_queue_depth = max(
                        self._max_queue_depth, self._queued_count
                    )
                    queued_record.ready.set()
                else:
                    self._dropped += 1
                self._submissions -= 1
                self._submission_condition.notify_all()

        if not accepted:
            self._logger.warning(
                "%s queue is full; rejected record (total_dropped=%d)",
                self._health_label.capitalize(),
                self.dropped,
            )
            return False
        return True

    def ensure_open(self) -> None:
        """Reject submissions after shutdown begins."""
        with self._state_lock:
            self._ensure_open_locked()

    def call_inline(self, operation: Callable[[], None]) -> None:
        """Run a synchronous operation while preventing concurrent shutdown."""
        with self._state_lock:
            self._ensure_open_locked()
            operation()

    def _ensure_open(self) -> None:
        """Reject submissions while the caller already holds the state lock."""
        self._ensure_open_locked()

    def _ensure_open_locked(self) -> None:
        """Reject operations after shutdown begins."""
        if self._closed:
            raise RuntimeError("Cannot submit work to a closed async queue.")

    def _run(self) -> None:
        """Consume records FIFO until the stop marker arrives."""
        next_health_log = monotonic() + self._health_interval()
        while True:
            try:
                item = self._queue.get(timeout=max(0.0, next_health_log - monotonic()))
            except Empty:
                self._log_health()
                next_health_log = monotonic() + self._health_interval()
                continue

            try:
                if item is _STOP:
                    return
                if not isinstance(item, _QueuedRecord):
                    raise TypeError(f"Unexpected async queue item: {item!r}")
                item.ready.wait()

                with self._state_lock:
                    self._queued_count -= 1

                try:
                    self._consume(item.value)
                except BaseException:
                    with self._state_lock:
                        self._failures += 1
                    self._logger.exception(
                        "%s; the writer will continue",
                        self._failure_message(item.value),
                    )
                else:
                    with self._state_lock:
                        self._written += 1

                if monotonic() >= next_health_log:
                    self._log_health()
                    next_health_log = monotonic() + self._health_interval()
            finally:
                self._queue.task_done()

    def _log_health(self) -> None:
        """Log a snapshot of queue depth and write counters."""
        with self._state_lock:
            written = self._written
            enqueued = self._enqueued
            queue_depth = self._queued_count
            dropped = self._dropped
            failures = self._failures
            worker_alive = self._thread is not None and self._thread.is_alive()

        self._logger.info(
            "%s health: sink=%s written=%d enqueued=%d "
            "queue_depth=%d dropped=%d failures=%d worker_alive=%s",
            self._health_label.capitalize(),
            self._sink_name,
            written,
            enqueued,
            queue_depth,
            dropped,
            failures,
            worker_alive,
        )

    def close(self) -> bool:
        """Stop accepting work, drain the queue, and join its worker.

        Returns:
            Whether this call initiated shutdown.
        """
        with self._close_lock:
            with self._state_lock:
                if self._closed:
                    return False
                self._closed = True
                while self._submissions:
                    self._submission_condition.wait()

            if self._thread is not None:
                self._queue.put(_STOP)
                self._thread.join()
            self._log_health()
            return True
