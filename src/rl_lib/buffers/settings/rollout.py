"""Configuration for PPO rollout collection and return estimation."""

from pydantic import Field, PositiveInt

from rl_lib.config_base import StrictModel


class RolloutSettings(StrictModel):
    """Rollout sizing and discounting options used by the PPO buffer."""

    steps_per_env: PositiveInt = Field(
        default=1024, description="Transitions collected per environment per update."
    )
    gamma: float = Field(
        default=0.99, ge=0, le=1, description="Discount factor for return estimation."
    )
    gae_lambda: float = Field(
        default=0.95, ge=0, le=1, description="Lambda parameter for GAE."
    )
    bootstrap_through_termination: bool = Field(
        default=False,
        description=(
            "Treat terminated transitions as continuing by bootstrapping from the "
            "final observation value, before autoreset. Termination still "
            "stops GAE recursion. Use for continuing-task formulations with dense "
            "rewards rather than a sparse terminal win reward. Since all terminated "
            "transitions bootstrap regardless of reason, reward shaping must "
            "penalize undesirable endings when needed. Truncations always "
            "bootstrap from their final observation."
        ),
    )
