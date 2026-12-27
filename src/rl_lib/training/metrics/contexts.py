"""Data containers passed between training steps and metric producers."""

from dataclasses import dataclass

import torch as T
from torch.distributions import Distribution
from torch.optim import Optimizer


@dataclass
class UpdateContext:
    values: T.Tensor
    returns: T.Tensor
    dist: Distribution


@dataclass
class RolloutContext:
    """Rollout tensors passed to rollout metric producers.

    Attributes:
        action: Actions taken, shape ``(batch, seq, action_dim)``.
        returns: GAE returns, shape ``(batch, seq)``.
        advantages: GAE advantages, shape ``(batch, seq)``.
        dones: Episode-start flags, shape ``(batch, seq)``.
        values: Critic value estimates, shape ``(batch, seq)``.
        hidden_state: Recurrent hidden states, shape
            ``(num_layers, batch, seq, hidden_size)``, or ``None``.
        prev_action: Previous actions, shape
            ``(batch, seq, 1, action_dim)``, or ``None``.
    """

    action: T.Tensor
    returns: T.Tensor
    advantages: T.Tensor
    dones: T.Tensor
    values: T.Tensor
    hidden_state: T.Tensor | None = None
    prev_action: T.Tensor | None = None


@dataclass
class OptimizationContext:
    optimizer: Optimizer
