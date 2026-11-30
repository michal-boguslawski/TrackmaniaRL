import torch as T
from torch.distributions import Beta

from rl_lib.training.metrics.contexts import UpdateContext


def calculate_beta_concentrations(
    update_context: UpdateContext,
) -> dict[str, T.Tensor]:
    dist = update_context.dist.base_dist
    assert isinstance(dist, Beta)
    alphas = dist.concentration1.mean(0)
    betas = dist.concentration0.mean(0)
    variances = dist.variance.mean(0)
    stds = dist.stddev.mean(0)
    metrics = {
        **{f"dist/alpha_{i}": value for i, value in enumerate(alphas)},
        **{f"dist/beta_{i}": value for i, value in enumerate(betas)},
        **{f"dist/variance_{i}": variance for i, variance in enumerate(variances)},
        **{f"dist/std_{i}": std for i, std in enumerate(stds)},
    }
    return metrics


def calculate_per_step_entropy(
    update_context: UpdateContext,
) -> dict[str, T.Tensor]:
    dist = update_context.dist
    entropy = dist.base_dist.entropy().mean(0)
    metrics = {f"dist/entropy_{i}": value for i, value in enumerate(entropy)}
    return metrics
