"""Rollout buffer with GAE computation for PPO.

Stores transitions from vectorized environments and computes returns/advantages
using Generalized Advantage Estimation. Handles the shift between stored done
flags (marking step *end*) and returned dones (marking frame *start* of new
episode) to align with Agent's temporal masking convention.
"""

from dataclasses import dataclass, fields

import torch as T

from rl_lib.buffers.settings.rollout import RolloutSettings


@dataclass(slots=True, frozen=True)
class RolloutStep:
    """Single transition stored in the rollout buffer.

    Attributes:
        observation: Raw observation (NHWC, uint8) of shape (num_envs, H, W, C).
        action: Action taken, shape (num_envs, action_dim).
        old_log_probs: Log-prob of action under old policy, shape (num_envs,).
        reward: Scalar reward, shape (num_envs,).
        terminated: Boolean, true if episode terminated at this step.
        truncated: Boolean, true if episode truncated (time limit) at this step.
        final_value: Bootstrap value estimate for an episode's final
            observation, shape (num_envs,).
        critic_value: Value estimate V(s), shape (num_envs,), or ``None``.
        hidden_state: Recurrent hidden state before the step, shape
            ``(num_layers, num_envs, hidden_size)``, or ``None`` for conv1d.
        prev_action: Previous action, shape ``(num_envs, action_dim)``, or
            ``None``.
    """

    observation: T.Tensor
    action: T.Tensor
    old_log_probs: T.Tensor
    reward: T.Tensor
    terminated: T.Tensor
    truncated: T.Tensor
    final_value: T.Tensor
    critic_value: T.Tensor | None = None
    hidden_state: T.Tensor | None = None
    prev_action: T.Tensor | None = None


class RolloutBuffer:
    """Preallocated circular storage for PPO rollouts with GAE.

    Allocates field tensors on the first step and copies subsequent transitions
    into circular slots. When full, computes returns and advantages using GAE
    with configurable handling of termination vs truncation (bootstrap through
    truncation by default, optionally bootstrap through termination, and stop
    advantage recursion at either).

    The buffer stores done flags as produced by env.step() (marking the step
    that *ended* an episode), but get() returns dones shifted by one column
    so they mean "this frame is the first of a new episode" — the convention
    Agent._get_mask_window uses while collecting.
    """

    windowed_keys = ("observation", "terminated", "truncated", "prev_action")

    def __init__(
        self,
        config: RolloutSettings,
        stack_size: int,
    ) -> None:
        """Initialize the rollout buffer.

        Args:
            config: RolloutSettings with buffer_size, gamma, gae_lambda.
            stack_size: Number of frames in temporal window (for obs/done padding).
        """
        self.cfg = config
        self.size = config.steps_per_env
        self._stack_size = stack_size
        self.gamma = config.gamma
        self.gae_lambda = config.gae_lambda
        self._buffer: dict[str, T.Tensor] = {}
        self._transition_index = 0
        self._window_index = 0
        self._transition_count = 0
        self._window_count = 0
        self._counter: int = 0
        self.reset()

    def is_full(self) -> bool:
        """Check if buffer has collected enough steps for an update."""
        return self._counter == self.size

    def _allocate_storage(self, step: RolloutStep) -> None:
        """Allocate all rollout tensors from the first step's tensor metadata."""
        values = {field.name: getattr(step, field.name) for field in fields(step)}
        window_capacity = self.size + self._stack_size - 1
        self._buffer = {
            key: value.new_empty(
                (
                    window_capacity if key in self.windowed_keys else self.size,
                    *value.shape,
                )
            )
            for key, value in values.items()
            if value is not None
        }

    def _write(self, key: str, value: T.Tensor, index: int) -> None:
        """Copy a step tensor into its preallocated circular slot."""
        storage = self._buffer[key]
        if value.shape != storage.shape[1:]:
            raise ValueError(
                f"{key} shape changed from {tuple(storage.shape[1:])} "
                f"to {tuple(value.shape)}"
            )
        if value.dtype != storage.dtype or value.device != storage.device:
            raise ValueError(
                f"{key} dtype/device changed from {storage.dtype}/{storage.device} "
                f"to {value.dtype}/{value.device}"
            )
        storage[index].copy_(value)

    def _ordered(self, key: str, windowed: bool = False) -> T.Tensor:
        """Return chronological storage, concatenating only when it wraps."""
        if windowed:
            count = self._window_count
            cursor = self._window_index
            capacity = self.size + self._stack_size - 1
        else:
            count = self._transition_count
            cursor = self._transition_index
            capacity = self.size

        start = (cursor - count) % capacity
        end = start + count
        storage = self._buffer[key]
        if end <= capacity:
            ordered = storage[start:end]
        else:
            ordered = T.cat((storage[start:], storage[: end - capacity]), dim=0)
        return ordered.movedim(0, 1)

    def _append_window_values(self, values: dict[str, T.Tensor]) -> None:
        """Write one observation-aligned column and advance its shared cursor."""
        for key in ("observation", "terminated", "truncated"):
            self._write(key, values[key], self._window_index)
        self._window_index = (self._window_index + 1) % (
            self.size + self._stack_size - 1
        )
        self._window_count = min(
            self._window_count + 1, self.size + self._stack_size - 1
        )

    def add(self, step: RolloutStep) -> None:
        """Copy one vectorized environment step into the rollout storage.

        Args:
            step: RolloutStep containing all transition data for one env step.
        """
        if not self._buffer:
            self._allocate_storage(step)

        values = {field.name: getattr(step, field.name) for field in fields(step)}

        if self._window_count == 0:
            for _ in range(self._stack_size - 1):
                self._append_window_values(values)

        self._append_window_values(values)
        for key, item in values.items():
            if key not in self.windowed_keys and item is not None:
                self._write(key, item, self._transition_index)

        self._transition_index = (self._transition_index + 1) % self.size
        self._transition_count = min(self._transition_count + 1, self.size)

        self._counter += 1

    @staticmethod
    def compute_returns_and_advantages(
        reward: T.Tensor,
        critic_value: T.Tensor,
        terminated: T.Tensor,
        truncated: T.Tensor,
        gamma: float,
        gae_lambda: float,
        final_value: T.Tensor | None = None,
        *,
        bootstrap_through_termination: bool = False,
    ) -> tuple[T.Tensor, T.Tensor]:
        """Compute GAE returns and advantages.

        Bootstraps through truncation using its final-observation value. When
        ``bootstrap_through_termination`` is enabled, terminated transitions
        bootstrap from the final-observation value as well. Advantage recursion
        stops at either kind of episode boundary in both modes.

        Args:
            reward: Tensor of shape (batch, length - 1).
            critic_value: Tensor of shape (batch, length).
            terminated: Boolean tensor of shape (batch, length - 1).
            truncated: Boolean tensor of shape (batch, length - 1).
            gamma: Discount factor.
            gae_lambda: GAE lambda parameter.
            final_value: Bootstrap value estimate for an episode's final
                observation, shape ``(batch, length - 1)``, or ``None`` to use
                ``critic_value[:, 1:]``.
            bootstrap_through_termination: Whether terminated transitions
                bootstrap from the final-observation value. When disabled,
                termination does not bootstrap. Truncations use
                ``final_value`` when supplied.
        Returns:
            Tuple of (returns, advantages), each shape (batch, length - 1).
        """
        dones = T.logical_or(terminated, truncated)
        next_value = critic_value[:, 1:]
        if final_value is not None:
            use_final_value = truncated | (terminated & bootstrap_through_termination)
            next_value = T.where(use_final_value, final_value, next_value)
        bootstrap = T.logical_not(terminated) | bootstrap_through_termination
        delta = (
            reward
            + gamma * next_value * bootstrap
            - critic_value[:, :-1]
        )
        decay = gamma * gae_lambda * T.logical_not(dones).to(dtype=reward.dtype)
        advantages = delta
        offset = 1
        while offset < reward.shape[1]:
            shifted_advantages = T.cat(
                (advantages[:, offset:], T.zeros_like(advantages[:, :offset])),
                dim=1,
            )
            shifted_decay = T.cat(
                (decay[:, offset:], T.zeros_like(decay[:, :offset])),
                dim=1,
            )
            advantages = advantages + decay * shifted_advantages
            decay = decay * shifted_decay
            offset *= 2
        returns = advantages + critic_value[:, :-1]
        return returns, advantages

    def get(
        self, gamma: float | None = None, gae_lambda: float | None = None
    ) -> dict[str, T.Tensor]:
        """Compute returns/advantages and return flattened batch for PPO update.

        Returns tensors with batch dimension (num_envs) and a sequence dimension
        for minibatch sampling. The done flags are shifted so they
        indicate "this frame starts a new episode". Stored rollout fields may
        be views into the circular storage; callers should treat them as
        read-only. Returns and advantages are newly computed tensors.

        Args:
            gamma: Override discount factor (default: config.gamma).
            gae_lambda: Override GAE lambda (default: config.gae_lambda).

        Returns:
            Dict with keys:
            - observation: (batch, length + stack_size - 2, H, W, C)
            - action: (batch, length - 1, action_dim)
            - old_log_probs: (batch, length - 1)
            - critic_value: (batch, length - 1)
            - returns: (batch, length - 1)
            - advantages: (batch, length - 1)
            - dones: (batch, length + stack_size - 2) — shifted flags
            - hidden_state: (num_layers, batch, length - 1, hidden_size) or None
            - prev_action: (batch, length - 1, action_dim) or None
        """
        gamma = self.gamma if gamma is None else gamma
        gae_lambda = self.gae_lambda if gae_lambda is None else gae_lambda
        if not self._buffer:
            raise ValueError("cannot compute a batch from an empty rollout buffer")
        buffer = {
            key: self._ordered(key, windowed=key in self.windowed_keys)
            for key in self._buffer
        }
        returns, advantages = self.compute_returns_and_advantages(
            buffer["reward"][:, :-1],
            buffer["critic_value"],
            buffer["terminated"][:, (self._stack_size - 1) : -1],
            buffer["truncated"][:, (self._stack_size - 1) : -1],
            gamma,
            gae_lambda,
            buffer["final_value"][:, :-1],
            bootstrap_through_termination=self.cfg.bootstrap_through_termination,
        )
        episode_ends = T.logical_or(buffer["terminated"], buffer["truncated"])
        # `dones` has to answer "is this frame the first of a new episode", the
        # question `Agent._get_mask_window` asks while collecting: a frame is
        # history only if no episode boundary precedes it inside the window. The
        # stored flags answer a different question - "did stepping at this frame
        # end the episode" - and that boundary belongs to the *next* frame. So
        # the flags move one column to the right, and the leading columns that
        # `observation` fills by duplicating step 0 start no episode.
        dones = T.cat(
            [
                T.zeros_like(episode_ends[:, : self._stack_size]),
                episode_ends[:, self._stack_size - 1 : -1],
            ],
            dim=1,
        )

        flat = {
            "observation": buffer["observation"][:, :-1],
            "action": buffer["action"][:, :-1],
            "old_log_probs": buffer["old_log_probs"][:, :-1],
            "critic_value": buffer["critic_value"][:, :-1],
            "returns": returns,
            "advantages": advantages,
            "dones": dones[:, :-1],
            "hidden_state": buffer["hidden_state"].transpose(1, 2)[:, :, :-1]
            if "hidden_state" in buffer
            else None,
            "prev_action": buffer["prev_action"][:, :-1]
            if "prev_action" in buffer
            else None,
        }
        return flat

    def reset_counter(self) -> None:
        """Reset step counter without clearing buffer (for multi-epoch updates)."""
        self._counter = 0

    def reset(self) -> None:
        """Clear buffer and reset counter.

        Tensors are allocated lazily on the next ``add``. Observation and done
        fields reserve ``size + stack_size - 1`` slots for initial padding.
        """
        self._buffer = {}
        self._transition_index = 0
        self._window_index = 0
        self._transition_count = 0
        self._window_count = 0
        self.reset_counter()

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"size={self.size}, "
            f"stack_size={self._stack_size}, "
            f"counter={self._counter}/{self.size}, "
            f"is_full={self.is_full()})"
        )

    def config(self) -> dict[str, int | float | str | bool]:
        """Hyperparameters, suitable for mlflow.log_params (with a prefix)."""
        return {
            "size": self.size,
            "stack_size": self._stack_size,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "bootstrap_through_termination": self.cfg.bootstrap_through_termination,
        }
