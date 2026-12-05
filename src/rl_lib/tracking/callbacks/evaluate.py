"""Collector callback for background periodic and final policy evaluation."""

from __future__ import annotations

from functools import partial
from logging import getLogger
from typing import Any

import torch as T
from gymnasium.vector import VectorEnv

from rl_lib.envs.eval_env import eval_env_settings
from rl_lib.envs.make_env import make_env
from rl_lib.envs.settings.env import EnvironmentSettings
from rl_lib.evaluation.inference import run_inference
from rl_lib.evaluation.utils import (
    prepare_results
)
from rl_lib.policy.policy import Policy
from rl_lib.tracking.callbacks.background import SingleFlightWorker
from rl_lib.tracking.callbacks.base import Callback, CallbackEvent
from rl_lib.tracking.config.callbacks.evaluation import EvaluationCallbackSettings
from rl_lib.tracking.sinks.base import MetricsSink

logger = getLogger(__name__)


class EvaluationCallback(Callback):
    """Evaluate the current policy periodically and after training completes.

    Each scheduled job uses an independent policy snapshot and a worker-owned
    evaluation environment. Jobs run in the background and use single-flight
    scheduling so slow episodes cannot create an unbounded backlog.

    Attributes:
        cfg: Evaluation settings for interval, episode count, and diagnostics.
        _worker: Single-flight worker that owns the evaluation environment.
    """

    def __init__(
        self,
        logger: MetricsSink,
        config: EvaluationCallbackSettings,
        base_env: EnvironmentSettings,
        device: T.device | str = "cpu",
        run_seed: int | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Initialize evaluation callback.

        Args:
            logger: Tracking sink for evaluation metrics and summaries.
            config: Evaluation settings including environment, interval, episodes.
            base_env: Training environment settings used to build the evaluation
                environment.
            device: Device for environment observations and inference.
            run_seed: Optional seed used when resetting the evaluation environment.
            *args: Ignored compatibility arguments.
            **kwargs: Ignored compatibility keyword arguments.
        """
        self.cfg = config
        self._logger = logger
        self.device = device
        self.run_seed = run_seed

        self._environment_settings = eval_env_settings(
            base_env,
            num_envs=self.cfg.num_envs,
        )
        self._worker = SingleFlightWorker(
            lambda: make_env(self._environment_settings, device=self.device),
            lambda env: env.close(),
            name="evaluation",
        )

    def _run_evaluation(
        self,
        env: VectorEnv,
        policy: Policy,
        step: int,
        periodic_due: bool,
        final_due: bool,
    ) -> None:
        """Run and log one scheduled evaluation job."""
        logger.debug("Start evaluation on %s", self.cfg.on_event)
        results = run_inference(
            policy,
            env,
            episodes=self.cfg.episodes,
            seed=self.run_seed,
            device=self.device,
            deterministic=True,
        )

        if periodic_due and not final_due:
            metrics = prepare_results(results, "eval/episode")
            if metrics:
                self._logger.log_metrics(metrics["summary"], step)

        if final_due:
            summary = prepare_results(results, "eval/final")
            if summary:
                self._logger.log_evaluation(summary)
                self._logger.log_metrics(summary["summary"], step)

        if self.cfg.stochastic_diagnostic:
            diagnostic_results = run_inference(
                policy,
                env,
                episodes=self.cfg.episodes,
                seed=self.run_seed,
                device=self.device,
                deterministic=False,
            )
            diagnostic = prepare_results(
                diagnostic_results,
                "eval/diagnostic/stochastic",
            )
            if diagnostic:
                self._logger.log_evaluation(
                    diagnostic,
                    artifact_path="evaluation/stochastic_diagnostic.json",
                )
                self._logger.log_metrics(diagnostic["summary"], step)

    def on_event(
        self,
        event: CallbackEvent,
        step: int = 0,
        policy: Policy | None = None,
        **kwargs: Any,
    ) -> None:
        periodic_due = (
            event == self.cfg.on_event
            and step % self.cfg.interval == 0
            and event is not CallbackEvent.ROLLOUT_END
        )
        final_due = event == self.cfg.on_event and event is CallbackEvent.ROLLOUT_END

        if not (periodic_due or final_due):
            return

        if policy is None:
            raise TypeError("Missing policy")

        self._worker.submit(
            lambda: partial(
                self._run_evaluation,
                policy=policy.fork(),
                step=step,
                periodic_due=periodic_due,
                final_due=final_due,
            ),
            must_run=final_due,
        )

    def flush(self, *args, **kwargs) -> None:
        """Keep collector flushes non-blocking while evaluation runs."""

    def close(self) -> None:
        """Drain evaluation and close its environment on the worker thread."""
        self._worker.close()
