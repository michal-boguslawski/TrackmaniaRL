"""Tests for policy inference and evaluation result summaries."""

import numpy as np
import pytest
import torch as T

from rl_lib.evaluation.inference import run_inference
from rl_lib.evaluation.models import EpisodeResult
from rl_lib.evaluation.utils import (
    get_results_from_info,
    prepare_mean_stats_from_results,
    prepare_results_summary,
)

OBSERVATION_SHAPE = (96, 96, 1)


class _TorchVectorEnv:
    def __init__(self, num_envs=2, horizon=2):
        self.num_envs = num_envs
        self.horizon = horizon
        self.steps = T.zeros(num_envs, dtype=T.int64)
        self.reset_seed = None

    def reset(self, seed=None):
        self.reset_seed = seed
        self.steps.zero_()
        return T.zeros(self.num_envs, *OBSERVATION_SHAPE, dtype=T.uint8), {}

    def step(self, action):
        self.steps += 1
        rewards = T.ones(self.num_envs)
        terminated = self.steps >= self.horizon
        truncated = T.zeros_like(terminated)
        observation = T.zeros(self.num_envs, *OBSERVATION_SHAPE, dtype=T.uint8)
        self.steps[terminated] = 0
        return observation, rewards, terminated, truncated, {}


def test_get_results_from_info_reads_masked_same_step_episode_stats():
    info = {
        "final_info": {
            "episode": {"r": np.array([4.0, 0.0]), "l": np.array([12, 0])},
            "_episode": np.array([True, False]),
        }
    }

    assert get_results_from_info(info) == [EpisodeResult(reward=4.0, length=12)]


def test_mean_stats_and_summary_use_current_result_fields():
    results = [EpisodeResult(2.0, 4), EpisodeResult(6.0, 8)]

    assert prepare_mean_stats_from_results(results, "eval/episode") == {
        "eval/episode/reward": 4.0,
        "eval/episode/length": 6,
        "eval/episode/std": pytest.approx(2.828427),
    }
    summary = prepare_results_summary(results, "eval/final")
    assert summary["episodes"] == [
        {"length": 4, "reward": 2.0},
        {"length": 8, "reward": 6.0},
    ]
    assert summary["summary"]["eval/final/episodes"] == 2
    assert summary["summary"]["eval/final/reward_std"] == pytest.approx(2.828427)


def test_run_inference_collects_complete_vector_step_and_restores_mode(policy):
    env = _TorchVectorEnv(num_envs=2, horizon=2)
    policy.train()

    results = run_inference(policy, env, episodes=3, seed=5)

    assert [(result.reward, result.length) for result in results] == [(2.0, 2)] * 4
    assert env.reset_seed == 5
    assert policy.training


def test_run_inference_preserves_eval_mode(policy):
    env = _TorchVectorEnv(num_envs=1, horizon=1)
    policy.eval()

    run_inference(policy, env, episodes=1)

    assert not policy.training


def test_run_inference_rejects_non_positive_episode_budget(policy):
    with pytest.raises(ValueError, match="at least 1"):
        run_inference(policy, _TorchVectorEnv(), episodes=0)


def test_empty_result_summaries_are_empty():
    assert prepare_mean_stats_from_results([], "eval") == {}
    assert prepare_results_summary([], "eval") == {}
