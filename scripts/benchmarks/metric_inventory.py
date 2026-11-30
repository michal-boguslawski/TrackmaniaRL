"""Dump every metric name PPO training emits, grouped by prefix.

`docs/metrics.md` documents what each metric means and what to cross-check it
against. That table drifts silently: a metric added to the losses never has to
touch the docs, and nothing fails when the two disagree. Regenerate the name
inventory with this script and fold the result back in:

    uv run --extra cpu python scripts/benchmarks/metric_inventory.py

It collects one short rollout through a tiny CPU network and runs a full update
at ``Verbosity.ALL``, so the emitted names are the real ones rather than the
ones a reader assumes. Emitting a name here still proves nothing about whether
its value is meaningful; only the tests do that.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Any

import torch as T

from rl_lib.buffers.settings.rollout import RolloutSettings
from rl_lib.networks.actor import Actor
from rl_lib.networks.critic import VCritic
from rl_lib.networks.encoder import Encoder
from rl_lib.networks.settings.actor import ActorSettings
from rl_lib.networks.settings.cnn import CNNSettings
from rl_lib.networks.settings.critic import VCriticSettings
from rl_lib.networks.settings.encoder import EncoderConfig
from rl_lib.networks.settings.layer import ConvLayerSettings, LinearLayerSettings
from rl_lib.networks.settings.temporal import TemporalSettings
from rl_lib.policy.history import History
from rl_lib.policy.policy import Policy
from rl_lib.tracking.callbacks.base import Callback, CallbackEvent, CallbackList
from rl_lib.tracking.verbosity import Verbosity
from rl_lib.training.ppo.config.optimization import PPOOptimizationSettings
from rl_lib.training.ppo.config.trainer import PPOTrainerSettings
from rl_lib.training.ppo.modules import ActorCritic
from rl_lib.training.ppo.trainer import PPOTrainer
from rl_lib.training.transitions import Transition

NUM_ENVS = 2
SIZE = 4
STACK_SIZE = 2
ACTION_DIM = 3
OBSERVATION_SHAPE = (96, 96, 1)


class _MetricCapture(Callback):
    """Collect metric names the trainer sends through its callback interface."""

    def __init__(self) -> None:
        self.names: set[str] = set()

    def on_event(self, event: CallbackEvent, **kwargs: Any) -> None:
        """Collect names from callback events that carry metrics."""
        metrics = kwargs.get("metrics")
        if isinstance(metrics, dict):
            self.names.update(metrics)

    def flush(self) -> None:
        """Satisfy the callback interface; metrics are captured synchronously."""


def _tiny_encoder_config() -> EncoderConfig:
    """Build the current encoder configuration with small CPU-friendly widths."""
    return EncoderConfig(
        cnn=CNNSettings(
            conv_layers=[
                ConvLayerSettings(out_channels=4, kernel_size=3, stride=2),
            ],
            adaptive_pool_size=2,
            hidden_layers=[LinearLayerSettings(out_dim=8)],
            out_dim=8,
        ),
        temporal=TemporalSettings(out_dim=8),
        stack_size=STACK_SIZE,
    )


def _build_policy_and_modules() -> tuple[Policy, ActorCritic]:
    """Build a compact policy and its trainable actor-critic modules."""
    encoder = Encoder(
        observation_dim=OBSERVATION_SHAPE[-1],
        config=_tiny_encoder_config(),
    )
    actor = Actor(
        action_dim=ACTION_DIM,
        in_dim=encoder.out_dim,
        settings=ActorSettings(
            hidden_layers=[LinearLayerSettings(out_dim=8, activation="gelu")]
        ),
        action_low=[-1.0, 0.0, 0.0],
        action_high=[1.0, 1.0, 1.0],
    )
    critic = VCritic(
        in_dim=encoder.out_dim,
        settings=VCriticSettings(
            hidden_layers=[LinearLayerSettings(out_dim=8, activation="gelu")]
        ),
    )
    modules = ActorCritic(encoder=encoder, actor=actor, critic=critic)
    policy = Policy(
        encoder=encoder,
        actor=actor,
        history=History(STACK_SIZE),
    )
    return policy, modules


def _run_tiny_update(policy: Policy, trainer: PPOTrainer) -> None:
    """Collect one short rollout and perform one PPO update."""
    policy.reset()
    for step in range(SIZE):
        observation = T.randint(
            0,
            256,
            (NUM_ENVS, *OBSERVATION_SHAPE),
            dtype=T.uint8,
        )
        done = T.zeros(NUM_ENVS, dtype=T.bool)
        action, extras = policy.act(observation, done)
        transition = Transition(
            obs=observation,
            action=action,
            reward=T.rand(NUM_ENVS),
            terminated=done,
            truncated=done,
            next_obs=observation,
            extras=extras,
            info={},
        )
        trainer.observe(transition)
        trainer.maybe_update(step + 1)


def emitted_metric_names() -> list[str]:
    """Return every metric name a full PPO update sends to a backend."""
    T.manual_seed(0)
    policy, modules = _build_policy_and_modules()
    capture = _MetricCapture()
    trainer = PPOTrainer(
        modules=modules,
        config=PPOTrainerSettings(
            optimizer={
                "learning_rates": {
                    "cnn_lr": 1e-4,
                    "sequence_encoder_lr": 1e-4,
                    "actor_lr": 1e-4,
                    "critic_lr": 1e-4,
                }
            },
            optimization=PPOOptimizationSettings(minibatch_size=2, epochs=1),
            rollout=RolloutSettings(steps_per_env=SIZE),
        ),
        total_steps=SIZE * NUM_ENVS,
        callbacks=CallbackList([capture]),
        verbosity=Verbosity.ALL,
    )
    _run_tiny_update(policy, trainer)
    return sorted(capture.names)


def group_by_prefix(names: list[str]) -> dict[str, list[str]]:
    """Group metric names by their ``prefix/`` namespace."""
    grouped: dict[str, list[str]] = defaultdict(list)
    for name in names:
        grouped[name.split("/", 1)[0]].append(name)
    return dict(sorted(grouped.items()))


def main() -> int:
    """Print the inventory as a Markdown table body."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--namespace",
        nargs="*",
        help="only show these prefixes (default: all)",
    )
    args = parser.parse_args()

    grouped = group_by_prefix(emitted_metric_names())
    for prefix, names in grouped.items():
        if args.namespace and prefix not in args.namespace:
            continue
        print(f"### `{prefix}/`\n")
        for name in names:
            print(f"- `{name}`")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
