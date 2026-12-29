"""Stateful policy inference over image observations and temporal history."""

from __future__ import annotations

from copy import deepcopy

import torch as T

from rl_lib.networks.actor import Actor
from rl_lib.networks.encoder import Encoder
from rl_lib.networks.temporal import TemporalEncoderOutput
from rl_lib.policy.history import History
from rl_lib.policy.masks import episode_mask
from rl_lib.training.ppo.modules import ActorCritic


class Policy:
    """Select actions using encoder, actor, and per-environment temporal state.

    Maintains a frame history for ``conv1d`` encoders and a recurrent hidden
    state plus previous action for ``gru`` encoders. The encoder and actor are
    normally shared with PPO's training modules; :meth:`fork` creates an
    independent copy suitable for concurrent inference.
    """

    def __init__(self, encoder: Encoder, actor: Actor) -> None:
        """Initialize a policy.

        Args:
            encoder: Image and temporal feature encoder.
            actor: Action-distribution network.
        """
        self._encoder = encoder
        self._actor = actor
        self._history = History(encoder.stack_size) if encoder.stack_size > 1 else None
        self._hidden_state: T.Tensor | None = None
        self._prev_action: T.Tensor | None = None

    def encode(
        self,
        obs: T.Tensor,
        done: T.Tensor,
        h: T.Tensor | None = None,
        prev_action: T.Tensor | None = None,
    ) -> TemporalEncoderOutput:
        """Encode observations and append frame features to temporal history.

        When ``encoder.stack_size == 1``, no frame history is maintained and
        a one-step sequence is passed to the temporal encoder.

        Args:
            obs (T.Tensor): Raw uint8 observations with shape
                ``(batch, height, width, channel)``.
            done (T.Tensor): Episode-start flags with shape ``(batch,)``.
            h (T.Tensor | None): Recurrent hidden state with shape
                ``(num_layers, batch, out_dim)``, or ``None`` for the conv1d
                encoder.
            prev_action (T.Tensor | None): Previous action with shape
                ``(batch, action_dim)`` for GRU encoders with
                ``use_prev_action`` enabled, or ``None``.

        Returns:
            TemporalEncoderOutput: Per-step features with shape
                ``(batch, seq, out_dim)`` and the updated recurrent hidden state
                (or ``None`` for the conv1d encoder).
        """
        features = self._encoder.frame_features(obs)
        if self._history is None:
            return self._encoder.aggregate(
                feats=features.unsqueeze(1),
                mask=done.unsqueeze(1),
                h=h,
                prev_action=(
                    prev_action.unsqueeze(1) if prev_action is not None else None
                ),
            )

        self._history.push(features, done)
        windowed_features, windowed_done = self._history.peek()

        temporal = self._encoder.aggregate(
            feats=windowed_features,
            mask=episode_mask(windowed_done),
            h=h,
            prev_action=prev_action,
        )
        return temporal

    def encode_successor(
        self,
        final_obs: T.Tensor,
        truncated: T.Tensor,
    ) -> TemporalEncoderOutput:
        """Encode truncated successor observations without advancing policy state.

        Args:
            final_obs (T.Tensor): Raw successor observations for the truncated
                environments with shape
                ``(num_truncated, height, width, channel)``.
            truncated (T.Tensor): Boolean vector selecting the environments
                that truncated, with shape ``(num_envs,)``.

        Returns:
            TemporalEncoderOutput: Per-step successor features with shape
                ``(num_truncated, seq, out_dim)`` and, for GRU encoders, the
                hidden state corresponding to the selected environments.
        """

        features = self._encoder.frame_features(final_obs)
        if self._history is None:
            hidden_state = (
                self._hidden_state[:, truncated]
                if self._hidden_state is not None
                else None
            )
            previous_action = (
                self._prev_action[truncated]
                if self._prev_action is not None
                else None
            )
            return self._encoder.aggregate(
                feats=features.unsqueeze(1),
                h=hidden_state,
                prev_action=(
                    previous_action.unsqueeze(1)
                    if previous_action is not None
                    else None
                ),
            )

        windowed_features, _ = self._history.peek()

        windowed_features = T.concat(
            [windowed_features[truncated, 1:], features.unsqueeze(1)], dim=1
        )

        return self._encoder.aggregate(windowed_features)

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
            obs (T.Tensor): Raw uint8 observations with shape
                ``(batch, height, width, channel)``.
            done (T.Tensor): Episode-start flags with shape ``(batch,)``.
            temperature (float | None): Optional actor-distribution temperature.
            deterministic (bool): Use the action mean instead of sampling.

        Returns:
            tuple[T.Tensor, dict[str, T.Tensor]]: Actions with shape
                ``(batch, action_dim)`` and extras containing ``log_probs``
                with shape ``(batch, action_dim)``, ``temporal`` features with
                shape ``(batch, out_dim)``, ``hidden_state`` with shape
                ``(num_layers, batch, out_dim)`` (or ``None`` for conv1d), and
                ``prev_action`` with shape ``(batch, action_dim)``.
        """
        if self._prev_action is None:
            self._prev_action = T.zeros(
                obs.shape[0],
                self._actor.action_dim,
                device=obs.device,
            )
        prev_action = self._prev_action.masked_fill(done.unsqueeze(-1), 0.0)

        hidden_state = self._hidden_state
        if hidden_state is not None:
            hidden_state = hidden_state.masked_fill(
                done.unsqueeze(0).unsqueeze(-1), 0.0
            )

        with T.no_grad():
            temporal = self.encode(obs, done, h=hidden_state, prev_action=prev_action)

            temporal_features = temporal.features[:, -1]
            action_dist, action = self._actor(temporal_features, temperature)

        if not deterministic:
            action = action_dist.sample()

        log_probs = action_dist.log_prob(action)

        if hidden_state is None and temporal.hidden_state is not None:
            hidden_state = T.zeros_like(temporal.hidden_state)

        extras = {
            "log_probs": log_probs,
            "temporal": temporal_features,
            "hidden_state": hidden_state,
            "prev_action": prev_action,
        }

        self._hidden_state = temporal.hidden_state
        self._prev_action = action.clone().detach()

        return (action, extras)

    def fork(self) -> Policy:
        """Create an independent model snapshot for inference.

        Module weights and buffers are deep-copied synchronously on the calling
        thread, before the returned policy can be used by a background worker.
        The temporal frame history and recurrent state are not copied; the
        returned policy starts with fresh empty history and hidden state, so
        subsequent optimizer updates and mode changes cannot affect either
        policy.

        Returns:
            A policy with independent encoder and actor weights and fresh
            temporal state.
        """
        # Deep-copy together to preserve any parameter sharing between modules.
        encoder, actor = deepcopy((self._encoder, self._actor))
        return Policy(
            encoder=encoder,
            actor=actor,
        )

    def reset(self) -> None:
        """Clear the policy's temporal history and recurrent state."""
        if self._history:
            self._history.reset()
        self._hidden_state = None
        self._prev_action = None

    @classmethod
    def from_actor_critic(cls, modules: ActorCritic) -> Policy:
        """Create a policy from an actor-critic network.

        Args:
            modules (ActorCritic): Network supplying the shared encoder and
                actor.

        Returns:
            A policy wrapping ``modules``' encoder and actor with fresh
            temporal history and recurrent state.
        """
        return cls(encoder=modules.encoder, actor=modules.actor)
