"""Stateful policy inference over image observations and temporal history."""

from __future__ import annotations

from copy import deepcopy

import torch as T

from rl_lib.networks.actor import Actor
from rl_lib.networks.encoder import Encoder
from rl_lib.policy.history import History
from rl_lib.policy.masks import episode_mask
from rl_lib.training.ppo.modules import ActorCritic


class Policy:
    """Select actions using encoder, actor, and per-environment history.

    The encoder and actor are normally shared with PPO's training modules.
    :meth:`fork` creates an independent snapshot suitable for concurrent
    inference.
    """

    def __init__(self, encoder: Encoder, actor: Actor) -> None:
        """Initialize a policy.

        Args:
            encoder: Image and temporal feature encoder.
            actor: Action-distribution network.
        """
        self._encoder = encoder
        self._actor = actor
        self._history = History(encoder.stack_size)

    def encode(self, obs: T.Tensor, done: T.Tensor) -> T.Tensor:
        """Encode observations and append frame features to temporal history.

        Args:
            obs: Raw uint8 observations with shape
                ``(batch, height, width, channel)``.
            done: Episode-start flags with shape ``(batch,)``.

        Returns:
            Aggregated temporal features with shape ``(batch, feature)``.
        """
        features = self._encoder.frame_features(obs)
        self._history.push(features, done)
        windowed_features, windowed_done = self._history.peek()

        temporal = self._encoder.aggregate(
            windowed_features,
            episode_mask(windowed_done),
        )
        return temporal

    def encode_successor(
        self,
        final_obs: T.Tensor,
        truncated_indices: T.Tensor,
    ) -> T.Tensor:
        """Encode truncated successor observations without advancing history.

        Args:
            final_obs: Raw successor observations with shape
                ``(batch, height, width, channel)``.
            truncated_indices: Indices selecting environments that truncated.

        Returns:
            Aggregated successor features with shape ``(batch, feature)``.
        """
        history = self._history.select(truncated_indices)

        features = self._encoder.frame_features(final_obs)

        history.push(
            features,
            T.zeros(
                features.shape[0],
                dtype=T.bool,
                device=features.device,
            ),
        )

        windowed_features, windowed_done = history.peek()

        return self._encoder.aggregate(
            windowed_features,
            episode_mask(windowed_done),
        )

    def eval(self) -> None:
        """Set the encoder and actor to evaluation mode."""
        self._encoder.eval()
        self._actor.eval()

    def train(self) -> None:
        """Set the encoder and actor to training mode."""
        self._encoder.train()
        self._actor.train()

    @property
    def training(self) -> bool:
        """Whether the encoder is in training mode."""
        return self._encoder.training

    def act(
        self,
        obs: T.Tensor,
        done: T.Tensor,
        temperature: float | None = None,
        *,
        deterministic: bool = False,
    ) -> tuple[T.Tensor, dict[str, T.Tensor]]:
        """Choose actions and return replay data.

        Args:
            obs: Raw uint8 observations with shape
                ``(batch, height, width, channel)``.
            done: Episode-start flags with shape ``(batch,)``.
            temperature: Optional actor-distribution temperature.
            deterministic: Use the action mean instead of sampling.

        Returns:
            Actions and a mapping containing log probabilities and temporal
            features.
        """
        with T.no_grad():
            temporal = self.encode(obs, done)

            action_dist, action = self._actor(temporal, temperature)

        if not deterministic:
            action = action_dist.sample()

        log_probs = action_dist.log_prob(action)
        extras = {
            "log_probs": log_probs,
            "temporal": temporal,
        }
        return (action, extras)

    def fork(self) -> Policy:
        """Create an independent model and history snapshot for inference.

        Module weights and buffers are deep-copied synchronously on the calling
        thread, before the returned policy can be used by a background worker.
        The temporal history is copied as well, so subsequent optimizer updates,
        mode changes, and history pushes cannot affect either policy.

        Returns:
            A policy with independent encoder, actor, and history objects.
        """
        # Deep-copy together to preserve any parameter sharing between modules.
        encoder, actor = deepcopy((self._encoder, self._actor))
        return Policy(
            encoder=encoder,
            actor=actor,
        )

    def reset(self) -> None:
        """Clear the policy's temporal history."""
        self._history.reset()

    @classmethod
    def from_actor_critic(cls, modules: ActorCritic) -> Policy:
        """Create a policy from an actor-critic network.

        Args:
            modules: ActorCritic object

        Returns:
            A policy with independent encoder, actor, and history objects.
        """
        return cls(encoder=modules.encoder, actor=modules.actor)
