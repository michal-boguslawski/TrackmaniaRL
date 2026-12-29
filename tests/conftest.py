"""Shared test configuration and deterministic random seeds."""

from collections.abc import Iterator

import numpy as np
import pytest
import torch as T

from rl_lib.networks.actor import Actor
from rl_lib.networks.critic import VCritic
from rl_lib.networks.encoder import Encoder
from rl_lib.networks.settings.actor import ActorSettings
from rl_lib.networks.settings.cnn import CNNSettings
from rl_lib.networks.settings.critic import VCriticSettings
from rl_lib.networks.settings.encoder import EncoderConfig
from rl_lib.networks.settings.layer import ConvLayerSettings, LinearLayerSettings
from rl_lib.networks.settings.temporal import TemporalConv1dSettings
from rl_lib.policy.history import History
from rl_lib.policy.policy import Policy
from rl_lib.training.ppo.modules import ActorCritic


@pytest.fixture(autouse=True)
def deterministic_rngs() -> Iterator[None]:
    """Reset NumPy and PyTorch RNGs before each test."""
    T.manual_seed(0)
    np.random.seed(0)
    yield


@pytest.fixture
def encoder_config() -> EncoderConfig:
    """Provide a compact encoder configuration for unit tests."""
    return EncoderConfig(
        cnn=CNNSettings(
            conv_layers=[ConvLayerSettings(out_channels=4, kernel_size=3, stride=2)],
            adaptive_pool_size=2,
            hidden_layers=[LinearLayerSettings(out_dim=8)],
            output_settings=LinearLayerSettings(out_dim=8),
        ),
        temporal=TemporalConv1dSettings(
            conv_layers=[ConvLayerSettings(out_channels=8, kernel_size=3)]
        ),
        stack_size=2,
    )


@pytest.fixture
def encoder(encoder_config: EncoderConfig) -> Encoder:
    """Build the shared image and temporal encoder used in tests."""
    return Encoder(action_dim=3, observation_dim=1, config=encoder_config)


@pytest.fixture
def actor() -> Actor:
    """Build a compact Beta actor with CarRacing-shaped action bounds."""
    return Actor(
        action_dim=3,
        in_dim=8,
        settings=ActorSettings(
            hidden_layers=[LinearLayerSettings(out_dim=8, activation="gelu")]
        ),
        action_low=np.asarray([-1.0, 0.0, 0.0], dtype=np.float32),
        action_high=np.asarray([1.0, 1.0, 1.0], dtype=np.float32),
    )


@pytest.fixture
def critic() -> VCritic:
    """Build a compact value head."""
    return VCritic(
        in_dim=8,
        settings=VCriticSettings(
            hidden_layers=[LinearLayerSettings(out_dim=8, activation="gelu")]
        ),
    )


@pytest.fixture
def policy(encoder: Encoder, actor: Actor) -> Policy:
    """Build the current stateful policy API."""
    return Policy(encoder=encoder, actor=actor)


@pytest.fixture
def modules(encoder: Encoder, actor: Actor, critic: VCritic) -> ActorCritic:
    """Build the current shared-encoder actor-critic composition."""
    return ActorCritic(encoder=encoder, actor=actor, critic=critic)


@pytest.fixture
def observations():
    """Create raw uint8 NHWC observations."""

    def make(batch: int, fill: int | None = None) -> T.Tensor:
        if fill is None:
            return T.randint(0, 256, (batch, 96, 96, 1), dtype=T.uint8)
        return T.full((batch, 96, 96, 1), fill, dtype=T.uint8)

    return make
