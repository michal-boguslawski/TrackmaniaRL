"""Collector callback for background evaluation video recording."""

from functools import partial
from logging import getLogger
from typing import Any

import torch as T
from gymnasium.vector import AutoresetMode, VectorEnv
import gymnasium as gym

from rl_lib.envs.eval_env import eval_env_settings
from rl_lib.envs.make_env import make_env
from rl_lib.envs.settings.env import EnvironmentSettings
from rl_lib.envs.settings.wrappers.record_video import RecordVideoWrapperSettings
from rl_lib.evaluation.inference import run_inference
from rl_lib.evaluation.utils import prepare_results
from rl_lib.paths import RunPaths
from rl_lib.policy.policy import Policy
from rl_lib.tracking.callbacks.background import SingleFlightWorker
from rl_lib.tracking.callbacks.base import Callback, CallbackEvent
from rl_lib.tracking.callbacks.utils import stop_video_recording
from rl_lib.tracking.config.callbacks.record_video import RecordVideoCallbackSettings
from rl_lib.tracking.sinks.base import MetricsSink

logger = getLogger(__name__)


def find_env_wrapper(
    env: gym.Env,
    wrapper_type: type[gym.Wrapper],
) -> gym.Env | None:
    current = env

    while isinstance(current, gym.Wrapper):
        if isinstance(current, wrapper_type):
            return current
        current = current.env

    return None


class RecordVideoCallback(Callback):
    """Record policy evaluation videos at regular intervals.

    A dedicated worker creates, steps, and closes its recording environment.
    Each job uses an independent policy snapshot, and overlapping triggers are
    skipped rather than queued.

    Attributes:
        cfg: Video settings including interval and output folder.
        _worker: Single-flight worker that owns the recording environment.
    """

    def __init__(
        self,
        logger: MetricsSink,
        config: RecordVideoCallbackSettings,
        base_env: EnvironmentSettings,
        run_paths: RunPaths,
        device: T.device | str = "cpu",
        run_seed: int | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Initialize video recording callback.

        Args:
            logger: Tracking sink for video metrics and artifacts.
            config: Video settings including interval and output folder.
            base_env: Training environment settings used to build the recording
                environment.
            run_paths: Run paths used to select the video output directory.
            device: Device for environment observations and inference.
            run_seed: Optional seed used when resetting the recording environment.
            *args: Ignored compatibility arguments.
            **kwargs: Ignored compatibility keyword arguments.
        """
        self.cfg = config
        self._logger = logger
        self.device = device
        self.run_seed = run_seed

        self._environment_settings = eval_env_settings(
            base_env,
            recording=RecordVideoWrapperSettings(
                video_folder=str(run_paths.video_dir),
                episode_trigger=lambda _: True,
            ),
            autoreset_mode=AutoresetMode.NEXT_STEP,
        )
        self._worker = SingleFlightWorker(
            lambda: make_env(self._environment_settings, device=self.device),
            lambda env: env.close(),
            name="video recording",
        )

    def _record(self, env: VectorEnv, policy: Policy, step: int) -> None:
        """Run one episode and enqueue its metrics and video artifact.

        Args:
            env: Worker-owned recording environment.
            policy: Independent policy snapshot for this recording.
            step: Training step associated with the trigger.
        """
        logger.debug("Recording video...")
        results = run_inference(
            policy,
            env,
            episodes=1,
            seed=self.run_seed,
            device=self.device,
        )

        metrics = prepare_results(results, "video/episode")
        if metrics:
            self._logger.log_metrics(metrics["summary"], step)

        vector_env = env
        while isinstance(vector_env, gym.vector.VectorWrapper):
            vector_env = vector_env.unwrapped
        if not isinstance(vector_env, gym.vector.SyncVectorEnv):
            return
        recorder = find_env_wrapper(
            vector_env.envs[0],
            gym.wrappers.RecordVideo,
        )
        if not recorder:
            return
        
        video_path = stop_video_recording(recorder)

        logger.debug(f"Video saved in {video_path}")
        if video_path is not None:
            self._logger.log_artifact(str(video_path), "videos")

    def on_event(
        self,
        event: CallbackEvent,
        step: int = 0,
        policy: Policy | None = None,
        **kwargs: Any,
    ) -> None:
        if (
            event is CallbackEvent.ENV_STEP and step % self.cfg.interval == 0
        ) or event is CallbackEvent.ROLLOUT_END:
            if policy is None:
                raise TypeError("Missing policy")

            self._worker.submit(
                lambda: partial(
                    self._record,
                    policy=policy.fork(),
                    step=step,
                )
            )

    def flush(self) -> None:
        """Keep collector flushes non-blocking while video recording runs."""

    def close(self) -> None:
        """Drain recording and close its environment on the worker thread."""
        self._worker.close()
