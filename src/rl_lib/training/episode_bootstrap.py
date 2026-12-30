"""Shared helpers for bootstrapping values at episode boundaries."""

from collections.abc import Callable
from typing import Any

import numpy as np
import torch as T


def episode_bootstrap_mask(
    terminated: T.Tensor,
    truncated: T.Tensor,
    bootstrap_through_termination: bool,
) -> T.Tensor:
    """Select episode endings whose final observations need a bootstrap value.

    Args:
        terminated: Boolean tensor with shape ``(num_envs,)``.
        truncated: Boolean tensor with shape ``(num_envs,)``.
        bootstrap_through_termination: Whether terminated endings bootstrap.

    Returns:
        Boolean tensor with shape ``(num_envs,)`` selecting truncations and,
        optionally, terminations.
    """
    return truncated | (terminated & bootstrap_through_termination)


def stack_final_observations(
    info: dict[str, Any],
    bootstrap_mask: T.Tensor,
    device: T.device | str,
) -> T.Tensor:
    """Stack only the final observations needed for value bootstrapping.

    Gymnasium's same-step vector autoreset stores final observations under
    ``final_obs`` and marks their presence under ``_final_obs``.

    Args:
        info: Vector-environment info returned by ``env.step``.
        bootstrap_mask: Boolean tensor with shape ``(num_envs,)`` selecting
            environments that require a final-observation value.
        device: Device for the returned tensor.

    Returns:
        Final observations with shape ``(num_bootstrapped, height, width,
        channel)``.

    Raises:
        RuntimeError: If the info dict omits final observations needed by the
            mask or does not provide one for every selected environment.
    """
    final_observations = info.get("final_obs")
    final_obs_mask = info.get("_final_obs")
    if final_observations is None or final_obs_mask is None:
        raise RuntimeError(
            "Vector environment omitted final observations required for bootstrapping"
        )

    mask = bootstrap_mask.to(device=device, dtype=T.bool)
    available = T.as_tensor(final_obs_mask, device=device, dtype=T.bool)
    if available.shape != mask.shape or not T.all(available[mask]):
        raise RuntimeError(
            "Vector environment omitted a final observation required for bootstrapping"
        )

    indices = np.flatnonzero(mask.detach().cpu().numpy())
    try:
        stacked = np.stack([final_observations[index] for index in indices])
    except (IndexError, TypeError, ValueError) as error:
        raise RuntimeError(
            "Could not stack final observations required for bootstrapping"
        ) from error
    return T.as_tensor(stacked, device=device)


def final_bootstrap_values(
    final_temporal: T.Tensor | None,
    bootstrap_mask: T.Tensor,
    current_value: T.Tensor,
    critic: Callable[[T.Tensor], T.Tensor],
) -> T.Tensor:
    """Evaluate final temporal features and scatter bootstrap values by env.

    Args:
        final_temporal: Encoded final observations with shape
            ``(num_bootstrapped, feature)`` in the order selected by
            ``bootstrap_mask``, or ``None`` if none are needed.
        bootstrap_mask: Boolean tensor with shape ``(num_envs,)`` selecting
            environments that need a bootstrap value.
        current_value: Current-state critic values with shape ``(num_envs,)``;
            used to create a same-shape zero-filled result.
        critic: Critic callable mapping features ``(batch, feature)`` to values
            ``(batch,)``.

    Returns:
        Tensor with shape ``(num_envs,)`` containing final-observation values
        at selected environments and zero elsewhere.

    Raises:
        RuntimeError: If bootstrapping is required but final features are absent.
        ValueError: If the number of final features does not match the mask.
    """
    final_value = T.zeros_like(current_value)
    mask = bootstrap_mask.to(device=current_value.device, dtype=T.bool)
    if not mask.any():
        return final_value
    if final_temporal is None:
        raise RuntimeError("Episode bootstrap requires final-observation features")

    expected_count = int(mask.sum().item())
    if final_temporal.shape[0] != expected_count:
        raise ValueError(
            "Final-observation feature count does not match the bootstrap mask: "
            f"expected {expected_count}, got {final_temporal.shape[0]}"
        )
    final_value[mask] = critic(final_temporal)
    return final_value
