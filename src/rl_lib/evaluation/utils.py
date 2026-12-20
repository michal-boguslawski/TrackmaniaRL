from __future__ import annotations

from collections.abc import Mapping
from statistics import mean, stdev
from typing import Any, TypedDict

from rl_lib.evaluation.models import EpisodeResult


class EpisodeDict(TypedDict):
    length: int
    reward: float


class ResultsSummary(TypedDict):
    episodes: int
    length_mean: float
    reward_mean: float
    reward_std: float
    reward_max: float
    reward_min: float
    win_rate: float


class PreparedResults(TypedDict):
    episodes: list[EpisodeDict]
    summary: dict[str, float]


def get_results_from_info(
    info: dict[str, Any], stats_key: str = "episode"
) -> list[EpisodeResult] | None:
    episode_info = info.get("final_info")
    if not isinstance(episode_info, Mapping) or stats_key not in episode_info:
        episode_info = info

    mask_key = f"_{stats_key}"
    if stats_key in episode_info and mask_key in episode_info:
        dones = episode_info[mask_key]
        rewards = episode_info[stats_key]["r"][dones]
        lengths = episode_info[stats_key]["l"][dones]
        return [EpisodeResult(float(r), int(l)) for r, l in zip(rewards, lengths)]


def prepare_results(
    results: list[EpisodeResult],
    prefix: str,
) -> PreparedResults | None:
    if not results:
        return None

    if len(results) == 1:
        r = results[0]
        return {
            "episodes": {"length": r.length, "reward": r.reward},
            "summary": {
                f"{prefix}/reward": r.reward,
                f"{prefix}/length": r.length,
                f"{prefix}/win": r.win,
            },
        }

    summary: dict[str, float] = {
        f"{prefix}/episodes": float(len(results)),
        f"{prefix}/length_mean": mean(r.length for r in results),
        f"{prefix}/reward_mean": mean(r.reward for r in results),
        f"{prefix}/reward_std": stdev(r.reward for r in results)
        if len(results) > 1
        else 0.0,
        f"{prefix}/reward_max": max(r.reward for r in results),
        f"{prefix}/reward_min": min(r.reward for r in results),
        f"{prefix}/win_rate": sum(r.win for r in results) / len(results),
    }

    episodes: list[EpisodeDict] = [
        {"length": r.length, "reward": r.reward} for r in results
    ]

    return {
        "episodes": episodes,
        "summary": summary,
    }
