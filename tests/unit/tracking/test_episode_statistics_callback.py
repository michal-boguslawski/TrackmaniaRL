"""Tests for completed-episode statistics logging timing."""

from unittest.mock import Mock

import numpy as np

from rl_lib.tracking.callbacks.base import CallbackEvent
from rl_lib.tracking.callbacks.episode_statistics import (
    EpisodeStatisticLoggerCallback,
)
from rl_lib.tracking.config.callbacks.episode_statistics import (
    EpisodeStatisticsCallbackSettings,
)


def _episode_info(
    returns: list[float], lengths: list[int]
) -> dict[str, object]:
    return {
        "_episode": np.ones(len(returns), dtype=bool),
        "episode": {
            "r": np.asarray(returns, dtype=np.float64),
            "l": np.asarray(lengths, dtype=np.float64),
        },
    }


def test_step_mode_logs_completed_episode_summary_immediately() -> None:
    logger = Mock()
    callback = EpisodeStatisticLoggerCallback(
        logger,
        EpisodeStatisticsCallbackSettings(mode="step", buffer_length=100),
    )

    callback.on_event(
        CallbackEvent.ENV_STEP,
        step=12,
        info=_episode_info([4.0, 8.0], [10, 20]),
    )

    logger.log_metrics.assert_called_once_with(
        {
            "train/episode/reward_mean": 6.0,
            "train/episode/length_mean": 15.0,
            "train/episode/n": 2.0,
        },
        step=12,
    )
    assert callback._buffer == []


def test_mean_mode_keeps_buffering_until_its_configured_boundary() -> None:
    logger = Mock()
    callback = EpisodeStatisticLoggerCallback(
        logger,
        EpisodeStatisticsCallbackSettings(mode="mean", buffer_length=2),
    )

    callback.on_event(
        CallbackEvent.ENV_STEP,
        step=12,
        info=_episode_info([4.0], [10]),
    )
    logger.log_metrics.assert_not_called()

    callback.on_event(
        CallbackEvent.ENV_STEP,
        step=13,
        info=_episode_info([8.0, 10.0], [20, 30]),
    )

    logger.log_metrics.assert_called_once_with(
        {
            "train/episode/reward_mean": 22.0 / 3.0,
            "train/episode/length_mean": 20.0,
            "train/episode/n": 3.0,
        },
        step=13,
    )


def test_step_mode_ignores_environment_steps_without_completed_episodes() -> None:
    logger = Mock()
    callback = EpisodeStatisticLoggerCallback(
        logger,
        EpisodeStatisticsCallbackSettings(mode="step"),
    )

    callback.on_event(
        CallbackEvent.ENV_STEP,
        step=12,
        info={
            "_episode": np.array([False, False]),
            "episode": {
                "r": np.array([0.0, 0.0]),
                "l": np.array([0.0, 0.0]),
            },
        },
    )

    logger.log_metrics.assert_not_called()
