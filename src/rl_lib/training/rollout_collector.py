"""Rollout collector: orchestrates environment steps, buffer filling, and training updates.

Coordinates the interaction between vectorized environments, the agent policy,
the rollout buffer, and the PPO trainer. Manages callbacks for logging,
video recording, and checkpointing at the rollout level.
"""

import numpy as np
import torch as T
from gymnasium.vector import VectorEnv
from tqdm import tqdm

from rl_lib.policy.policy import Policy
from rl_lib.tracking.callbacks.base import Callback, CallbackEvent
from rl_lib.training.base import Trainer
from rl_lib.training.transitions import Transition


class RolloutCollector:
    """Collects rollouts from vectorized environments and triggers PPO updates.

    Runs a loop of environment steps, storing transitions in the rollout buffer.
    When the buffer is full, calls the trainer to perform PPO epochs over the
    collected data. Handles truncated episode bootstrap value computation
    using Gymnasium's final_observation from vector env info dict.

    Attributes:
        env (VectorEnv): Vectorized Gymnasium environment.
        policy (Policy): Policy used to select actions and encode successors.
        trainer (Trainer): Trainer owning the rollout buffer and update loop.
        seed (int | None): Environment seed.
        _callbacks (Callback | None): Callbacks for rollout-level events.
    """

    def __init__(
        self,
        env: VectorEnv,
        policy: Policy,
        trainer: Trainer,
        callbacks: Callback | None = None,
        seed: int | None = None,
    ):
        """Initialize the rollout collector.

        Args:
            env (VectorEnv): Vectorized environment (must match trainer config).
            policy (Policy): Policy used for action selection and successor
                encoding at truncation.
            trainer (Trainer): Trainer observing transitions and running updates.
            callbacks (Callback | None): Callbacks for rollout-level events.
            seed (int | None): Random seed for environment reset.
        """
        self.env = env
        self.policy = policy
        self.trainer = trainer
        self.seed = seed
        self._callbacks = callbacks

    def _on_rollout_start(self, *args, **kwargs):
        """Notify callbacks that rollout collection is starting."""
        if self._callbacks:
            self._callbacks.on_event(CallbackEvent.ROLLOUT_START, *args, **kwargs)

    def _on_env_step(self, *args, **kwargs):
        """Notify callbacks of each environment step."""
        if self._callbacks:
            self._callbacks.on_event(CallbackEvent.ENV_STEP, *args, **kwargs)

    def _on_rollout_end(self, *args, **kwargs):
        """Notify callbacks that rollout collection has ended."""
        if self._callbacks:
            self._callbacks.on_event(CallbackEvent.ROLLOUT_END, *args, **kwargs)
            self._callbacks.flush()

    def _callback_flush(self):
        """Flush callback buffers (e.g., write metrics to MLflow)."""
        if self._callbacks:
            self._callbacks.flush()

    def run(
        self,
        training_steps: int,
        profiler: T.profiler.profile | None = None,
    ) -> None:
        """Main collection loop.

        Args:
            training_steps: Total number of vector-environment steps to collect.
            profiler: Optional active PyTorch profiler. Its schedule advances
                once per vector-environment iteration.
        """
        state, _ = self.env.reset(seed=self.seed)
        done = T.zeros(self.env.num_envs, dtype=T.bool).to(state.device)
        # self._on_rollout_start(config=self.config(training_steps))

        for i in tqdm(range(training_steps)):
            action, extras = self.policy.act(state, done)
            next_state, reward, terminated, truncated, info = self.env.step(action)
            transition = Transition.from_step(
                state, action, extras, next_state, reward, terminated, truncated, info
            )

            if truncated.any():
                final_observations = info.get("final_obs")
                final_obs_mask = info.get("_final_obs")

                if final_observations is None or final_obs_mask is None:
                    raise RuntimeError(
                        "Vector environment truncated an episode without providing its final observation"
                    )

                truncated_indices = truncated.nonzero(as_tuple=True)[0]

                final_obs_mask = T.as_tensor(final_obs_mask, device=state.device)

                if not T.all(final_obs_mask[truncated_indices]):
                    raise RuntimeError(
                        "Missing final observation for a truncated environment"
                    )

                final_t = T.as_tensor(
                    np.stack(final_observations[truncated.cpu().numpy()]),
                    device=state.device,
                )
                with T.no_grad():
                    extras["final_temporal"] = self.policy.encode_successor(
                        final_t,
                        truncated,
                    ).features[:, -1]

            self.trainer.observe(transition)

            state = transition.next_obs
            self._on_env_step(step=i, info=info, policy=self.policy)
            done = terminated | truncated

            updated = self.trainer.maybe_update(i)
            if updated:
                self._callback_flush()

            if profiler is not None:
                profiler.step()

        self._on_rollout_end(step=training_steps, policy=self.policy)
