"""PPO trainer orchestration, optimizer management, and rollout lifecycle."""

from dataclasses import fields
from logging import getLogger
from typing import Any

import torch as T
from torch.nn.utils import clip_grad_norm_
from torch.optim import Optimizer

from rl_lib.buffers.rollout_buffer import RolloutBuffer, RolloutStep
from rl_lib.policy.masks import episode_mask
from rl_lib.tracking.callbacks.base import Callback, CallbackEvent
from rl_lib.tracking.verbosity import Verbosity, as_verbosity
from rl_lib.training.episode_bootstrap import (
    episode_bootstrap_mask,
    final_bootstrap_values,
)
from rl_lib.training.metrics.contexts import OptimizationContext, RolloutContext
from rl_lib.training.metrics.factory import MetricsFactory
from rl_lib.training.ppo.config.trainer import PPOTrainerSettings
from rl_lib.training.ppo.losses import PPOLosses
from rl_lib.training.ppo.metrics.build import build_ppo_metrics_factory
from rl_lib.training.ppo.metrics.contexts import PPOUpdateContext
from rl_lib.training.ppo.metrics.update.policy import calculate_approx_kl
from rl_lib.training.ppo.modules import ActorCritic
from rl_lib.training.ppo.update_loop import run_ppo_update_loop
from rl_lib.training.schedulers.factory import build_scheduler
from rl_lib.training.transitions import Transition
from rl_lib.training.utils import build_optimizer

logger = getLogger(__name__)


class PPOTrainer:
    """PPO optimization loop with callbacks and adaptive hyperparameters.

    Manages the optimizer, scheduler, entropy coefficient decay, and the
    per-update training loop (epochs x minibatches). Callbacks receive
    metrics at start, minibatch, epoch, and end of each training call.

    Attributes:
        cfg (PPOTrainerSettings): Rollout, optimization, KL, and loss settings.
        modules (ActorCritic): Actor-critic network being optimized.
        stack_size (int): Temporal observation-window length.
        rollout_config: Rollout length and GAE settings.
        rollout_buffer (RolloutBuffer): Circular storage for collected steps.
        losses (PPOLosses): PPO loss calculator and entropy coefficient schedule.
        metrics_factory (MetricsFactory): Producers for training metrics.
    """

    def __init__(
        self,
        modules: ActorCritic,
        config: PPOTrainerSettings,
        total_steps: int,
        metrics_factory: MetricsFactory | None = None,
        callbacks: Callback | None = None,
        verbosity: int | Verbosity = Verbosity.ALL,
    ):
        """Initialize the PPO trainer.

        Args:
            modules: Actor and critic modules being optimized.
            config: PPO settings for rollout, optimization, and losses.
            total_steps: Total environment steps used to configure the scheduler.
            metrics_factory: Producers for rollout, update, and optimization
                metrics.
            callbacks: Callbacks for training events.
            verbosity: Metric detail level controlling which diagnostics are
                calculated and reported.

        Raises:
            ValueError: If verbosity is invalid or sequence minibatching is
                requested for a non-GRU encoder.
        """
        self.cfg = config
        self.modules = modules
        self.stack_size = self.modules.encoder.stack_size
        is_gru = modules.encoder.cfg.temporal.name == "gru"
        if config.optimization.minibatch_mode == "sequence" and not is_gru:
            raise ValueError("sequence minibatches require a GRU temporal encoder")
        self.rollout_config = config.rollout
        self.rollout_buffer = RolloutBuffer(self.rollout_config, self.stack_size)
        self._optimizer: Optimizer = build_optimizer(
            self.modules.optimizer_parameter_groups(
                self.cfg.optimizer.learning_rates,
                self.cfg.optimizer.weight_decay,
                self.cfg.optimizer.no_decay_weight_decay,
            ),
            self.cfg.optimizer.name,
            self.cfg.optimizer.eps,
        )
        self._callbacks = callbacks
        self._verbosity = as_verbosity(verbosity)
        self._scheduler = build_scheduler(
            self._optimizer,
            self.cfg.scheduler,
            total_steps=total_steps,
            steps_per_training=self.cfg.rollout.steps_per_env,
        )
        self.losses = PPOLosses(config.loss, verbosity=self._verbosity)
        self.metrics_factory = (
            metrics_factory
            if metrics_factory is not None
            else build_ppo_metrics_factory(self._verbosity)
        )

    def set_callbacks(self, callbacks: Callback) -> None:
        """Attach callbacks for training events."""
        self._callbacks = callbacks

    def observe(self, t: Transition) -> None:
        """Record one transition and its bootstrap values in the rollout buffer.

        Args:
            t (Transition): Environment transition carrying policy extras
                ``temporal``, ``log_probs``, ``hidden_state``, and
                ``prev_action``, plus ``final_temporal`` when a bootstrap value
                is required.
        """
        with T.no_grad():
            value = self.modules.critic(t.extras["temporal"])
            bootstrap_mask = episode_bootstrap_mask(
                t.terminated,
                t.truncated,
                self.rollout_config.bootstrap_through_termination,
            )
            final_value = final_bootstrap_values(
                t.extras.get("final_temporal"),
                bootstrap_mask,
                value,
                self.modules.critic,
            )
        self.rollout_buffer.add(
            RolloutStep(
                observation=t.obs,
                action=t.action,
                old_log_probs=t.extras["log_probs"],
                reward=t.reward,
                terminated=t.terminated,
                truncated=t.truncated,
                final_value=final_value,
                critic_value=value,
                hidden_state=t.extras.get("hidden_state"),
                prev_action=t.extras.get("prev_action"),
            )
        )

    def maybe_update(self, global_step: int) -> bool:
        """Run a PPO update if the rollout buffer is full.

        Args:
            global_step (int): Current environment step for callback logging.

        Returns:
            bool: Whether an update was performed.
        """
        if self.rollout_buffer.is_full():
            if self._callbacks:
                self._callbacks.on_event(CallbackEvent.TRAIN_START, step=global_step)
            batch = self.rollout_buffer.get()

            rollout_context = RolloutContext(
                batch["action"],
                batch["returns"],
                batch["advantages"],
                batch["dones"],
                batch["critic_value"],
                hidden_state=batch.get("hidden_state"),
                prev_action=batch.get("prev_action"),
            )
            if self._verbosity.logs_diagnostics:
                with T.no_grad():
                    rollout_metrics = self.metrics_factory.rollout.calculate(
                        rollout_context
                    )
            else:
                rollout_metrics = {}
            if self._callbacks:
                self._callbacks.on_event(
                    CallbackEvent.TRAIN_START,
                    step=global_step,
                    metrics=rollout_metrics,
                )
            self.modules.train()
            run_ppo_update_loop(
                batch=batch,
                stack_size=self.stack_size,
                optimization_settings=self.cfg.optimization,
                training_step=global_step,
                train_step=self.train_step,
                metrics_logger=self._callbacks,
                kl_control_settings=self.cfg.kl,
            )
            self.losses.entropy_decay.step()

            if self._callbacks:
                self._callbacks.on_event(CallbackEvent.TRAIN_END, step=global_step)
            self.rollout_buffer.reset_counter()

            if self._scheduler:
                self._scheduler.step()

            return True
        return False

    def train_step(
        self,
        observation: T.Tensor,
        action: T.Tensor,
        old_log_probs: T.Tensor,
        old_values: T.Tensor,
        returns: T.Tensor,
        advantages: T.Tensor,
        dones: T.Tensor | None = None,
        hidden_state: T.Tensor | None = None,
        prev_action: T.Tensor | None = None,
    ) -> dict[str, T.Tensor]:
        """Single minibatch gradient step.

        Args:
            observation (T.Tensor): Observation sequences
                ``(batch, seq, H, W, C)``. Sampled minibatches use ``seq=1``;
                sequence minibatches use ``batch=1`` for one environment.
            action (T.Tensor): Actions taken ``(transitions, action_dim)``.
            old_log_probs (T.Tensor): Log-probs under old policy
                ``(transitions, action_dim)``.
            old_values (T.Tensor): Value estimates under old policy
                ``(transitions,)``.
            returns (T.Tensor): GAE returns ``(transitions,)``.
            advantages (T.Tensor): GAE advantages ``(transitions,)``.
            dones (T.Tensor | None): Episode-start flags ``(batch, seq)``.
                Used for conv1d masking and to reset GRU state in sequence mode.
            hidden_state (T.Tensor | None): Recurrent hidden state before the
                first input frame, shape
                ``(num_layers, batch, hidden_size)``; the sequence minibatch
                batch dimension is one. ``None`` for conv1d.
            prev_action (T.Tensor | None): Previous action with shape
                ``(batch, seq, action_dim)``, or ``None``.

        Returns:
            dict[str, T.Tensor]: Loss and metric scalars for logging.
        """
        sequence_mode = self.cfg.optimization.minibatch_mode == "sequence"
        if sequence_mode and dones is None:
            raise ValueError("sequence-mode GRU training requires dones")
        action_dist, critic_values, action_mean = self.modules(
            observation,
            episode_mask(dones) if dones is not None else None,
            hidden_state=hidden_state,
            prev_action=prev_action,
            sequence_mode=sequence_mode,
            dones=dones,
        )
        log_probs = action_dist.log_prob(action)

        update_context = PPOUpdateContext(
            values=critic_values,
            returns=returns,
            dist=action_dist,
            old_log_probs=old_log_probs,
            new_log_probs=log_probs,
            advantages=advantages,
            actions=action_mean,
            old_values=old_values,
            actor_loss_cfg=self.cfg.loss.actor_loss_cfg,
            entropy_coef=self.losses.entropy_decay.coefficient,
        )
        loss = self.losses.calculate_losses(update_context)
        with T.no_grad():
            if self._verbosity.logs_diagnostics:
                update_metrics = self.metrics_factory.update.calculate(update_context)
            elif self.cfg.kl.hard_stop:
                approx_kl = calculate_approx_kl(
                    update_context, include_per_action=False
                )["approx_kl"]
                update_metrics = {"update/approx_kl": approx_kl}
            else:
                update_metrics = {}

        self._optimizer.zero_grad()
        loss.total.backward()

        optimization_context = OptimizationContext(optimizer=self._optimizer)
        with T.no_grad():
            optimization_metrics = (
                self.metrics_factory.optimization.calculate(optimization_context)
                if self._verbosity.logs_diagnostics
                else {}
            )
        clip_grad_norm_(self.modules.parameters(), 0.5)
        self._optimizer.step()

        loss_metrics = (
            {f.name: getattr(loss, f.name).detach() for f in fields(loss)}
            if self._verbosity.logs_core_losses
            else {}
        )
        return {
            **loss_metrics,
            **update_metrics,
            **optimization_metrics,
        }

    def config(self) -> dict[str, Any]:
        """Hyperparameters for MLflow logging."""
        return {}
