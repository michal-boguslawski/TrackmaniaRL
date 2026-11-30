"""Tests for policy-distribution metric calculations."""

import torch as T
from torch.distributions import AffineTransform, Beta, TransformedDistribution

from rl_lib.training.metrics.contexts import UpdateContext
from rl_lib.training.metrics.update.policy import calculate_beta_concentrations


def test_beta_metrics_are_scalar_per_action_dimension() -> None:
    """Concentration, variance, and standard deviation metrics are per action."""
    alpha = T.tensor([[2.0, 4.0, 1.0], [6.0, 8.0, 3.0]])
    beta = T.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 5.0]])
    distribution = TransformedDistribution(
        Beta(alpha, beta),
        AffineTransform(loc=-1.0, scale=2.0),
    )
    context = UpdateContext(
        values=T.empty(0),
        returns=T.empty(0),
        dist=distribution,
    )

    metrics = calculate_beta_concentrations(context)

    expected = {
        "dist/alpha_0": alpha[:, 0].mean(),
        "dist/alpha_1": alpha[:, 1].mean(),
        "dist/alpha_2": alpha[:, 2].mean(),
        "dist/beta_0": beta[:, 0].mean(),
        "dist/beta_1": beta[:, 1].mean(),
        "dist/beta_2": beta[:, 2].mean(),
    }
    variances = Beta(alpha, beta).variance
    standard_deviations = Beta(alpha, beta).stddev
    for index in range(alpha.shape[1]):
        expected[f"dist/variance_{index}"] = variances[:, index].mean()
        expected[f"dist/std_{index}"] = standard_deviations[:, index].mean()

    assert set(metrics) == set(expected)
    assert "dist/variance" not in metrics
    for name, value in expected.items():
        T.testing.assert_close(metrics[name], value)
    assert all(value.ndim == 0 for value in metrics.values())
