"""Minibatch generation for feed-forward and recurrent PPO updates."""

from collections.abc import Iterator

import numpy as np
import torch as T


def _transition_minibatches(
    total_transitions: int,
    minibatch_size: int,
    device: T.device,
    shuffle: bool,
) -> Iterator[T.Tensor]:
    """Yield flattened transition indices in minibatch-sized groups."""
    if shuffle:
        indices = T.as_tensor(
            np.random.permutation(np.arange(total_transitions)),
            dtype=T.long,
            device=device,
        )
        yield from indices.split(minibatch_size)
        return

    indices = T.arange(total_transitions, dtype=T.long, device=device)
    for start in range(0, total_transitions, minibatch_size):
        yield indices[start : start + minibatch_size]


def get_iid_minibatches(
    batch: dict[str, T.Tensor | None],
    minibatch_size: int,
    stack_size: int,
    shuffle: bool,
) -> Iterator[dict[str, T.Tensor | None]]:
    """Yield sampled transition rows with matching observation context.

    Feed-forward encoders receive their usual forward-looking frame stacks.
    Recurrent batches receive one frame and the hidden state stored at that
    transition, matching the rollout-time forward pass.

    Args:
        batch: Rollout tensors with leading dimensions ``(num_envs, time)``.
            Recurrent hidden state has shape
            ``(num_layers, num_envs, time, hidden_size)``.
        minibatch_size: Maximum number of sampled transitions per minibatch.
        stack_size: Configured frame-stack size for the feed-forward path.
        shuffle: Randomly permute transitions when true; otherwise preserve
            their flattened time-major order.

    Yields:
        Minibatch mappings with transition fields of leading size at most
        ``minibatch_size``. Recurrent inputs include one-frame observations
        and their collected initial hidden states.

    Raises:
        ValueError: If a GRU is used with a frame stack or rollout observation
            and done windows are too short.
    """
    if minibatch_size < 1:
        raise ValueError("minibatch_size must be positive")
    num_envs, transition_count, _ = batch["action"].shape
    observation = batch["observation"]
    dones = batch["dones"]
    if observation is None or dones is None:
        raise ValueError("observation and dones are required to build minibatches")
    device = batch["action"].device
    recurrent_state = batch.get("hidden_state")
    recurrent = recurrent_state is not None
    previous_actions = batch.get("prev_action")
    total_transitions = transition_count * num_envs

    if recurrent:
        if stack_size != 1:
            raise ValueError("GRU encoders require stack_size=1")
        if observation.shape[1] < transition_count or dones.shape[1] < transition_count:
            raise ValueError("rollout observation and done windows are too short")

    for flat_indices in _transition_minibatches(
        total_transitions, minibatch_size, device, shuffle
    ):
        env_indices = flat_indices.remainder(num_envs)
        time_indices = flat_indices.div(num_envs, rounding_mode="floor")

        if recurrent:
            assert recurrent_state is not None
            observation_windows = observation[env_indices, time_indices].unsqueeze(1)
            prev_actions = (
                previous_actions[env_indices, time_indices].unsqueeze(1)
                if previous_actions is not None
                else None
            )
            initial_hidden_state = recurrent_state[:, env_indices, time_indices]
            done_windows = None
        else:
            window_offsets = (
                T.arange(stack_size, device=device) if stack_size > 1 else None
            )
            if window_offsets is None:
                observation_windows = observation[env_indices, time_indices].unsqueeze(1)
                done_windows = dones[env_indices, time_indices].unsqueeze(1)
                prev_actions = (
                    previous_actions[env_indices, time_indices].unsqueeze(1)
                    if previous_actions is not None
                    else None
                )
            else:
                window_indices = time_indices.unsqueeze(1) + window_offsets
                window_env_indices = env_indices.unsqueeze(1)
                observation_windows = observation[
                    window_env_indices, window_indices
                ]
                done_windows = dones[window_env_indices, window_indices]
                prev_actions = (
                    previous_actions[window_env_indices, window_indices]
                    if previous_actions is not None
                    else None
                )
            initial_hidden_state = None

        yield {
            "observation": observation_windows,
            "action": batch["action"][env_indices, time_indices],
            "old_log_probs": batch["old_log_probs"][env_indices, time_indices],
            "old_values": batch["critic_value"][env_indices, time_indices],
            "returns": batch["returns"][env_indices, time_indices],
            "advantages": batch["advantages"][env_indices, time_indices],
            "dones": done_windows,
            "hidden_state": initial_hidden_state,
            "prev_action": prev_actions,
        }


def get_sequence_minibatches(
    batch: dict[str, T.Tensor | None],
    minibatch_size: int,
    shuffle: bool,
) -> Iterator[dict[str, T.Tensor | None]]:
    """Yield fixed-size GRU blocks that may span episode boundaries.

    Every minibatch contains one contiguous block from one environment. Its
    length is at most ``minibatch_size``, so observation and transition tensors
    need no padding and each valid transition is included exactly once. Tensor
    slices stay on the rollout device. Episode-start flags are returned with
    each block so the GRU can reset its state inside the sequence.

    Args:
        batch: Rollout tensors with leading dimensions ``(num_envs, time)``.
            Recurrent hidden state has shape
            ``(num_layers, num_envs, time, hidden_size)``.
        minibatch_size: Maximum block length and transition count per minibatch.
        shuffle: Randomly permute blocks when true.

    Yields:
        Minibatch mappings with observations and previous actions shaped
        ``(1, seq, ...)``, dones shaped ``(1, seq)``, and transition fields
        shaped ``(seq, ...)``. Dones are the shifted episode-start flags from
        the rollout batch.

    Raises:
        ValueError: If the minibatch size is not positive or rollout observation
            and done windows are too short.
    """
    if minibatch_size < 1:
        raise ValueError("minibatch_size must be positive")
    actions = batch["action"]
    observation = batch["observation"]
    dones = batch["dones"]
    if observation is None or dones is None:
        raise ValueError("observation and dones are required to build minibatches")
    num_envs, transition_count, _ = actions.shape
    if observation.shape[1] < transition_count or dones.shape[1] < transition_count:
        raise ValueError("rollout observation and done windows are too short")

    chunks: list[tuple[int, int, int]] = []
    for env_index in range(num_envs):
        for start in range(0, transition_count, minibatch_size):
            end = min(start + minibatch_size, transition_count)
            chunks.append((env_index, start, end))

    if shuffle:
        order = np.random.permutation(len(chunks)).tolist()
        chunks = [chunks[index] for index in order]

    previous_actions = batch.get("prev_action")
    recurrent_state = batch.get("hidden_state")

    for env_index, start, end in chunks:
        if recurrent_state is not None:
            initial_hidden_state = recurrent_state[
                :, env_index : env_index + 1, start
            ]
        else:
            initial_hidden_state = None

        yield {
            "observation": observation[env_index : env_index + 1, start:end],
            "action": actions[env_index, start:end],
            "old_log_probs": batch["old_log_probs"][env_index, start:end],
            "old_values": batch["critic_value"][env_index, start:end],
            "returns": batch["returns"][env_index, start:end],
            "advantages": batch["advantages"][env_index, start:end],
            "dones": dones[env_index : env_index + 1, start:end],
            "hidden_state": initial_hidden_state,
            "prev_action": (
                previous_actions[env_index : env_index + 1, start:end]
                if previous_actions is not None
                else None
            ),
        }
