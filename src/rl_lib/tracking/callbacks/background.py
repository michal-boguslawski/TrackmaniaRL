"""Single-flight background worker for evaluation and recording callbacks."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from logging import getLogger
from queue import Queue
from threading import Lock, Thread
from typing import TypeVar

T_Resource = TypeVar("T_Resource")
_STOP = object()
logger = getLogger(__name__)


class SingleFlightWorker[T_Resource]:
    """Run at most one prepared callback job at a time on a dedicated thread.

    A resource is created lazily and exclusively on the worker thread, reused
    by its jobs, and closed there after pending work drains. Ordinary triggers
    arriving while a job is being prepared or executed are skipped; jobs
    submitted with ``must_run=True`` are queued and drained in order.
    """

    def __init__(
        self,
        resource_factory: Callable[[], T_Resource],
        resource_closer: Callable[[T_Resource], None],
        *,
        name: str,
    ) -> None:
        """Initialize the worker, starting its thread on the first accepted job.

        Args:
            resource_factory: Create the worker-owned resource on the worker.
            resource_closer: Close that resource on the worker during shutdown.
            name: Short label used in logs and the thread name.
        """
        self._resource_factory = resource_factory
        self._resource_closer = resource_closer
        self._name = name
        self._queue: Queue[Callable[[T_Resource], None] | object] = Queue(maxsize=1)
        self._pending: deque[Callable[[T_Resource], None]] = deque()
        self._state_lock = Lock()
        self._close_lock = Lock()
        self._active = False
        self._closing = False
        self._closed = False
        self._accepted = 0
        self._skipped = 0
        self._failures: list[BaseException] = []
        self._thread: Thread | None = None

    @property
    def active(self) -> bool:
        """Whether a job is currently being prepared or executed."""
        with self._state_lock:
            return self._active

    @property
    def accepted(self) -> int:
        """Number of jobs accepted by this worker."""
        with self._state_lock:
            return self._accepted

    @property
    def skipped(self) -> int:
        """Number of triggers skipped because another job was active."""
        with self._state_lock:
            return self._skipped

    @property
    def failures(self) -> int:
        """Number of background jobs or resource closes that failed."""
        with self._state_lock:
            return len(self._failures)

    def submit(
        self,
        prepare: Callable[[], Callable[[T_Resource], None]],
        *,
        must_run: bool = False,
    ) -> bool:
        """Prepare on the caller thread and schedule one job if idle.

        ``prepare`` is called only after reserving the single-flight slot. This
        lets callers snapshot mutable model state on the training thread without
        copying models for triggers that are going to be skipped. When
        ``must_run`` is true, the prepared job is queued behind the active job
        instead of being skipped.

        Args:
            prepare: Build a worker job, normally capturing an immutable policy
                snapshot and the event's step values.
            must_run: Queue this job if another job is active rather than
                skipping it.

        Returns:
            Whether the job was accepted. Must-run jobs are accepted even when
            another job is active.

        Raises:
            RuntimeError: If shutdown has started.
            BaseException: If job preparation raises.
        """
        with self._state_lock:
            if self._closing or self._closed:
                raise RuntimeError(f"Cannot submit work to closed {self._name} worker.")
            if self._active:
                if not must_run:
                    self._skipped += 1
                    skipped = self._skipped
                    logger.warning(
                        "%s trigger skipped because a job is still active "
                        "(total_skipped=%d)",
                        self._name.capitalize(),
                        skipped,
                    )
                    return False
                self._pending.append(prepare())
                self._accepted += 1
                return True
            self._active = True
            try:
                job = prepare()
                if self._thread is None:
                    thread = Thread(
                        target=self._run,
                        name=f"{self._name}-worker",
                        daemon=True,
                    )
                    thread.start()
                    self._thread = thread
                self._queue.put_nowait(job)
                self._accepted += 1
            except BaseException:
                self._active = False
                raise

        return True

    def close(self) -> None:
        """Stop accepting jobs, drain the active job, and join the worker.

        Worker failures are logged when they occur and surfaced on the first
        close call. The worker-owned resource is closed before this returns.
        Repeated close calls are harmless.

        Raises:
            RuntimeError: If a job or resource close failed.
        """
        with self._close_lock:
            with self._state_lock:
                if self._closed:
                    return
                self._closing = True
                thread = self._thread

            if thread is not None:
                self._queue.put(_STOP)
                thread.join()

            with self._state_lock:
                self._closed = True
                failures = tuple(self._failures)

            if failures:
                raise RuntimeError(
                    f"{self._name} background worker had "
                    f"{len(failures)} failure(s)"
                ) from failures[0]

    def _run(self) -> None:
        """Create, use, and close the resource on this worker thread."""
        resource: T_Resource | None = None
        try:
            while True:
                job = self._queue.get()
                if job is _STOP:
                    return

                while True:
                    try:
                        if resource is None:
                            resource = self._resource_factory()
                        job(resource)
                    except BaseException as exc:
                        with self._state_lock:
                            self._failures.append(exc)
                        logger.exception("%s background job failed", self._name)

                    with self._state_lock:
                        if self._pending:
                            job = self._pending.popleft()
                        else:
                            self._active = False
                            break
        finally:
            if resource is not None:
                try:
                    self._resource_closer(resource)
                except BaseException as exc:
                    with self._state_lock:
                        self._failures.append(exc)
                    logger.exception("%s worker resource close failed", self._name)
