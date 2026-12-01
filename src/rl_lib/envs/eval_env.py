from gymnasium.vector import AutoresetMode

from rl_lib.envs.settings.env import EnvironmentSettings
from rl_lib.envs.settings.wrappers.record_video import RecordVideoWrapperSettings


def eval_env_settings(
    base_env: EnvironmentSettings,
    *,
    autoreset_mode: AutoresetMode = AutoresetMode.SAME_STEP,
    recording: RecordVideoWrapperSettings | None = None,
    num_envs: int = 1,
) -> EnvironmentSettings:
    render_mode = "rgb_array" if recording else base_env.render_mode
    env_settings = base_env.model_copy(
        update={
            "num_envs": num_envs,
            "render_mode": render_mode,
            "vectorization_mode": "sync",
            "autoreset_mode": autoreset_mode,
            "normalize_rewards": False,
            "wrappers": ([recording] if recording else [])
            + [w for w in base_env.wrappers if not w.train_only],
        }
    )
    return env_settings
