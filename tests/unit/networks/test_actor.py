"""Tests for the bounded Beta-distribution actor head."""

import pytest
import torch as T
from torch.distributions import Distribution, TransformedDistribution

from rl_lib.networks.actor import Actor, StableTanhTransform
from rl_lib.networks.settings.actor import ActorSettings
from rl_lib.networks.settings.layer import LinearLayerSettings

ACTION_LOW = [-1.0, 0.0, 0.0]
ACTION_HIGH = [1.0, 1.0, 1.0]


def _actor() -> Actor:
    return Actor(
        action_dim=3,
        in_dim=8,
        settings=ActorSettings(
            hidden_layers=[LinearLayerSettings(out_dim=8, activation="gelu")]
        ),
        action_low=ACTION_LOW,
        action_high=ACTION_HIGH,
    )


def test_forward_returns_a_transformed_beta_and_action_mean():
    actor = _actor()

    distribution, action_mean = actor(T.randn(10, 8))

    assert isinstance(distribution, TransformedDistribution)
    assert isinstance(distribution, Distribution)
    assert distribution.sample().shape == (10, 3)
    assert distribution.log_prob(distribution.sample()).shape == (10, 3)
    assert action_mean.shape == (10, 3)
    assert T.isfinite(action_mean).all()


def test_sampled_actions_respect_each_action_bound():
    distribution, _ = _actor()(T.randn(512, 8))
    actions = distribution.sample()

    low = T.tensor(ACTION_LOW)
    high = T.tensor(ACTION_HIGH)
    assert (actions > low).all()
    assert (actions < high).all()


def test_action_mean_uses_environment_action_coordinates():
    actor = _actor()
    with T.no_grad():
        actor._network[-1].weight.zero_()
        actor._network[-1].bias.zero_()

    _, mean = actor(T.zeros(1, 8))

    T.testing.assert_close(mean, T.tensor([[0.0, 0.5, 0.5]]), atol=1e-6, rtol=0)


def test_lower_temperature_increases_concentration_and_reduces_variance():
    actor = _actor()
    inputs = T.randn(8, 8)

    cool, _ = actor(inputs, temperature=0.25)
    warm, _ = actor(inputs, temperature=2.0)

    assert (cool.base_dist.concentration0 > warm.base_dist.concentration0).all()
    assert (cool.base_dist.concentration1 > warm.base_dist.concentration1).all()
    assert (cool.base_dist.variance < warm.base_dist.variance).all()


def test_concentrations_remain_valid_for_extreme_inputs_and_temperatures():
    actor = _actor()
    inputs = T.randn(8, 8) * 10

    for temperature in (1e-3, 1.0, 1e3):
        distribution, mean = actor(inputs, temperature=temperature)
        assert (distribution.base_dist.concentration0 > 1).all()
        assert (distribution.base_dist.concentration1 > 1).all()
        assert T.isfinite(mean).all()
        assert T.isfinite(distribution.log_prob(distribution.rsample())).all()


def test_actor_parameters_receive_gradients_from_log_probability():
    actor = _actor()
    distribution, _ = actor(T.randn(8, 8))

    (-distribution.log_prob(distribution.rsample())).sum().backward()

    assert all(
        parameter.grad is not None and T.isfinite(parameter.grad).all()
        for parameter in actor.parameters()
    )


def test_action_bounds_must_match_action_dimension():
    with pytest.raises(ValueError, match="action bounds"):
        Actor(
            action_dim=3,
            in_dim=8,
            settings=ActorSettings(),
            action_low=[-1.0],
            action_high=[1.0],
        )


def test_stable_tanh_transform_is_finite_at_support_edges():
    transform = StableTanhTransform(epsilon=1e-6)
    y = T.tensor([[-1.0], [1.0]])

    assert T.isfinite(transform.log_abs_det_jacobian(T.zeros_like(y), y)).all()
    assert T.isfinite(transform._inverse(y)).all()
