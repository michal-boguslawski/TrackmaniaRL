from typing import TypeGuard

from torch.optim import Adam, AdamW, Optimizer
from torch.distributions import Distribution, TransformedDistribution

def build_optimizer(params: list[dict], optimizer_name: str, eps: float) -> Optimizer:
    opt_cls = Adam if optimizer_name == "Adam" else AdamW
    return opt_cls(params, eps=eps)


def has_base_dist(
    dist: Distribution,
) -> TypeGuard[TransformedDistribution]:
    return isinstance(dist, TransformedDistribution)
