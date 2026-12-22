from contextlib import ExitStack, closing

from gymnasium.spaces import Box

from rl_lib.checkpoints.base import CheckpointLoader
from rl_lib.checkpoints.mlflow_source import MlflowCheckpointSource
from rl_lib.device import resolve_device
from rl_lib.envs.eval_env import eval_env_settings
from rl_lib.envs.make_env import make_env
from rl_lib.evaluation.inference import run_inference
from rl_lib.evaluation.utils import PreparedResults, prepare_results
from rl_lib.policy.policy import Policy
from rl_lib.run_config import RunConfig
from rl_lib.training.base import BuildContext
from rl_lib.training.ppo.builder import build_ppo_actor_critic


def run(
    config: RunConfig,
    checkpoint_loader: CheckpointLoader,
    episodes: int = 1,
    num_envs: int = 1,
    device: str | None = None,
    run_seed: int | None = None,
) -> PreparedResults | None:
    """Run the evaluation script."""
    device = resolve_device(device or config.run.device)
    with ExitStack() as stack:
        env = stack.enter_context(
            closing(
                make_env(
                    eval_env_settings(config.environment, num_envs=num_envs),
                    device=device,
                )
            )
        )
        assert isinstance(env.observation_space.shape, tuple)
        assert isinstance(env.single_action_space, Box)
        build_ctx = BuildContext(
            config=config,
            device=device,
            verbosity=2,
            obs_shape=env.observation_space.shape,
            action_space=env.single_action_space,
        )
        policy = Policy.from_actor_critic(
            build_ppo_actor_critic(build_ctx, checkpoint_loader, device)
        )

        results = run_inference(
            policy,
            env,
            episodes=episodes,
            seed=run_seed,
            device=device,
            deterministic=True,
        )
    return prepare_results(results, "eval")


if __name__ == "__main__":
    source = MlflowCheckpointSource(tracking_uri="http://localhost:5000")
    run_ref = source.resolve_run(
        "CarRacing-v3", "splendid-skunk-20261221T221051Z-8911f7"
    )
    config = source.load_run_config(run_ref)
    checkpoint_loader = source.checkpoint_loader(run_ref, checkpoint_step="final")
    print(
        run(
            config, checkpoint_loader, episodes=1, num_envs=1, device="cpu", run_seed=42
        )
    )
