"""Configuration for asynchronous tracking I/O queues."""

from pydantic import Field, PositiveInt

from rl_lib.config_base import StrictModel


class AsyncQueueSettings(StrictModel):
    """Configure one bounded asynchronous tracking queue.

    Attributes:
        enabled: Run the queue's work on a dedicated background thread.
        maxsize: Maximum number of records waiting in the queue.
    """

    enabled: bool = Field(
        default=True,
        description="Run queue work on a dedicated background thread.",
    )
    maxsize: PositiveInt = Field(
        default=1024,
        description="Maximum number of records waiting in this queue.",
    )


class AsyncIOSettings(StrictModel):
    """Configure asynchronous I/O for each tracking work category.

    Metrics and artifacts use separate queues so potentially long artifact
    uploads cannot delay metric writes.

    Attributes:
        metrics: Bounded queue settings for scalar metric writes.
        artifacts: Bounded queue settings for checkpoints and other artifacts.
    """

    metrics: AsyncQueueSettings = Field(
        default_factory=lambda: AsyncQueueSettings(maxsize=1024),
        description="Queue configuration for scalar metric writes.",
    )
    artifacts: AsyncQueueSettings = Field(
        default_factory=lambda: AsyncQueueSettings(maxsize=16),
        description="Queue configuration for checkpoint and artifact writes.",
    )
