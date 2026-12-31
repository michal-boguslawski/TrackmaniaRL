"""PPO actor-critic module and optimizer parameter-group assembly."""

from typing import Any

import torch as T
from torch import nn
from torch.distributions import Distribution

from rl_lib.networks.actor import Actor
from rl_lib.networks.critic import VCritic
from rl_lib.networks.encoder import Encoder
from rl_lib.networks.utils import flatten_dict
from rl_lib.training.ppo.config.learning_rates import PPOLearningRateSettings


class ActorCritic(nn.Module):
    """Shared-encoder policy and value network with grouped parameters.

    Attributes:
        encoder: Shared observation encoder exposing CNN and temporal groups.
        actor: Policy head.
        critic: Value head.
    """

    def __init__(self, encoder: Encoder, actor: Actor, critic: VCritic):
        super().__init__()
        self.encoder = encoder
        self.actor = actor
        self.critic = critic

    def forward(
        self,
        x: T.Tensor,
        mask: T.Tensor | None = None,
        hidden_state: T.Tensor | None = None,
        prev_action: T.Tensor | None = None,
        sequence_mode: bool = False,
        dones: T.Tensor | None = None,
    ) -> tuple[Distribution, T.Tensor, T.Tensor]:
        """Encode observations and compute action distribution and value.

        Args:
            x (T.Tensor): Observation windows with shape
                ``(batch, seq, height, width, channel)``.
            mask (T.Tensor | None): Optional boolean frame mask with shape
                ``(batch, seq)``, applied by the conv1d encoder.
            hidden_state (T.Tensor | None): Recurrent hidden state with shape
                ``(num_layers, batch, out_dim)`` for GRU encoders, representing
                state immediately before the first input frame.
            prev_action (T.Tensor | None): Previous action with shape
                ``(batch, seq, action_dim)`` when ``use_prev_action`` is enabled.
            sequence_mode (bool): Train a loss for every time step instead of
                only each sequence's final output.
            dones (T.Tensor | None): Boolean episode-start flags with shape
                ``(batch, seq)``; true marks the first frame of a new episode
                and resets GRU hidden state before consuming that frame.

        Returns:
            tuple[Distribution, T.Tensor, T.Tensor]: Action distribution,
                critic values and action means with leading size ``batch`` in
                sampled mode or ``batch * seq`` in sequence mode.
        """
        temporal = self.encoder(
            x,
            mask,
            h=hidden_state,
            prev_action=prev_action,
            dones=dones,
        )
        if sequence_mode:
            if temporal.hidden_state is None:
                raise ValueError("sequence_mode requires a recurrent encoder")
            features = temporal.features.flatten(0, 1)
        else:
            features = temporal.features[:, -1]
        action_dist, action_mean = self.actor(features)
        critic_value = self.critic(features)
        return action_dist, critic_value, action_mean

    def optimizer_parameter_groups(
        self,
        learning_rates: PPOLearningRateSettings,
        weight_decay: float,
        no_decay_weight_decay: float,
    ) -> list[dict[str, Any]]:
        """Build optimizer groups from learning rates and weight-decay settings.

        Args:
            learning_rates (PPOLearningRateSettings): Per-component learning
                rates for CNN, temporal encoder, actor, and critic.
            weight_decay (float): Weight decay for decay parameters.
            no_decay_weight_decay (float): Weight decay for no-decay parameters.

        Returns:
            Parameter-group dictionaries with ``params``, ``lr``,
            ``weight_decay``, and ``name`` entries.
        """
        groups: list[dict[str, Any]] = []
        encoder_param_groups = self.encoder.parameter_groups()
        decay_weights = (
            ("decay", weight_decay),
            ("no_decay", no_decay_weight_decay),
        )
        components = (
            ("cnn", encoder_param_groups["cnn"], learning_rates.cnn_lr),
            (
                "temporal",
                encoder_param_groups["temporal"],
                learning_rates.sequence_encoder_lr,
            ),
            ("actor", self.actor.parameter_groups(), learning_rates.actor_lr),
            ("critic", self.critic.parameter_groups(), learning_rates.critic_lr),
        )

        for name, param_groups, lr in components:
            for decay_type, weight_decay_value in decay_weights:
                if decay_type in param_groups:
                    groups.append(
                        {
                            "params": param_groups[decay_type],
                            "lr": lr,
                            "weight_decay": weight_decay_value,
                            "name": f"{name}_{decay_type}",
                        }
                    )

        return groups

    def config(self) -> dict[str, int | float | str]:
        config_dict = {
            "actor": self.actor.config(),
            "critic": self.critic.config(),
            "encoder": self.encoder.config(),
        }
        return flatten_dict(config_dict)
