import torch as T
from torch.distributions import Beta

from rl_lib.training.metrics.contexts import UpdateContext
from rl_lib.training.utils import has_base_dist


def calculate_beta_concentrations(
    update_context: UpdateContext,
) -> dict[str, T.Tensor]:
    
    if has_base_dist(update_context.dist):
        dist = update_context.dist.base_dist
    else:
        dist = update_context.dist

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
    
    if has_base_dist(update_context.dist):
        dist = update_context.dist.base_dist
    else:
        dist = update_context.dist

    entropy = dist.entropy().mean(0)
    metrics = {f"dist/entropy_{i}": value for i, value in enumerate(entropy)}
    return metrics
