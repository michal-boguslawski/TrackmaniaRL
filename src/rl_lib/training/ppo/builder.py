# training/ppo/builder.py
import torch as T

from rl_lib.checkpoints.base import CheckpointLoader
from rl_lib.networks.actor import Actor
from rl_lib.networks.critic import VCritic
from rl_lib.networks.encoder import Encoder
from rl_lib.policy.policy import Policy
from rl_lib.training.base import BuildContext
from rl_lib.training.ppo.config.network import PPONetworkConfig
from rl_lib.training.ppo.metrics.build import build_ppo_metrics_factory
from rl_lib.training.ppo.modules import ActorCritic
from rl_lib.training.ppo.trainer import PPOTrainer


def build_ppo_actor_critic(
    ctx: BuildContext,
    checkpoint_loader: CheckpointLoader | None = None,
    device: T.device | None = None,
) -> ActorCritic:
    """Build the PPO actor-critic network from the build context.

    Args:
        ctx (BuildContext): Config, device, observation shape, and action space
            used to size the encoder, actor, and critic.
        checkpoint_loader (CheckpointLoader | None): Optional loader restoring
            module weights after construction.
        device (T.device | None): Target device; defaults to ``ctx.device``.

    Returns:
        ActorCritic: The constructed (optionally checkpoint-loaded) network.
    """
    cfg = ctx.config.algorithm.network
    device = device or ctx.device

    assert isinstance(cfg, PPONetworkConfig)
    encoder = Encoder(
        action_dim=ctx.action_space.shape[0],
        observation_dim=ctx.obs_shape[-1],
        config=cfg.encoder,
        # cnn_autocast_dtype=cfg.run.cnn_autocast,
    ).to(device)

    if device and device.type == "cuda" and ctx.config.run.channels_last:
        encoder.cnn.to(memory_format=T.channels_last)

    actor = Actor(
        action_dim=ctx.action_space.shape[0],
        in_dim=encoder.out_dim,
        settings=cfg.actor,
        action_low=ctx.action_space.low,
        action_high=ctx.action_space.high,
    ).to(device)
    critic = VCritic(encoder.out_dim, cfg.critic).to(device)
    modules = ActorCritic(encoder, actor, critic)

    if checkpoint_loader is not None:
        modules = checkpoint_loader.load(modules, device=device)

    return modules


def build_ppo(
    ctx: BuildContext, checkpoint_loader: CheckpointLoader | None = None
) -> tuple[Policy, PPOTrainer]:
    cfg = ctx.config

    modules = build_ppo_actor_critic(ctx, checkpoint_loader=checkpoint_loader)

    policy = Policy.from_actor_critic(modules)
    trainer = PPOTrainer(
        modules,
        cfg.algorithm.trainer,
        cfg.run.total_steps,
        metrics_factory=build_ppo_metrics_factory(ctx.verbosity),
        verbosity=ctx.verbosity,
    )  # builds optimizer, buffer, scheduler
    return policy, trainer
