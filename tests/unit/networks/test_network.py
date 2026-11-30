"""Tests for the current encoder, actor, critic composition."""

import torch as T
from torch.distributions import TransformedDistribution

from rl_lib.checkpoint_loaders import LocalCheckpointLoader
from rl_lib.training.ppo.modules import ActorCritic


def test_actor_critic_composes_sequence_encoding_and_heads(modules: ActorCritic):
    observations = T.randint(0, 256, (3, 2, 96, 96, 1), dtype=T.uint8)
    mask = T.zeros(3, 2, dtype=T.bool)

    distribution, values, action_mean = modules(observations, mask)

    assert isinstance(distribution, TransformedDistribution)
    assert distribution.sample().shape == (3, 3)
    assert values.shape == (3,)
    assert action_mean.shape == (3, 3)


def test_actor_critic_forward_is_differentiable(modules: ActorCritic):
    observations = T.randint(0, 256, (2, 2, 96, 96, 1), dtype=T.uint8)
    distribution, values, action_mean = modules(observations, T.zeros(2, 2, dtype=T.bool))
    loss = distribution.log_prob(action_mean).sum() + values.sum()

    loss.backward()

    assert all(
        parameter.grad is not None and T.isfinite(parameter.grad).all()
        for parameter in modules.parameters()
    )


def test_actor_critic_parameter_groups_cover_the_model_once(modules: ActorCritic):
    from rl_lib.training.ppo.config.learning_rates import PPOLearningRateSettings

    groups = modules.optimizer_parameter_groups(
        PPOLearningRateSettings(), weight_decay=0.01, no_decay_weight_decay=0.0
    )
    grouped_ids = [id(parameter) for group in groups for parameter in group["params"]]

    assert len(grouped_ids) == len(set(grouped_ids))
    assert set(grouped_ids) == {id(parameter) for parameter in modules.parameters()}


def test_local_checkpoint_loader_restores_actor_critic_state(tmp_path, modules):
    path = tmp_path / "modules.pt"
    T.save(modules.state_dict(), path)
    expected = {key: value.clone() for key, value in modules.state_dict().items()}
    with T.no_grad():
        for parameter in modules.parameters():
            parameter.add_(1.0)

    assert LocalCheckpointLoader(path).load(modules, "cpu") is modules
    for key, value in modules.state_dict().items():
        T.testing.assert_close(value, expected[key])
