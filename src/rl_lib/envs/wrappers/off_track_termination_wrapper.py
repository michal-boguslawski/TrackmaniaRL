"""Dense reward shaping for driving beyond the CarRacing road edge.

The wrapper reads the car pose and generated track centerline from Gymnasium's
CarRacing environment. These simulator attributes are internal APIs and should
be kept isolated here.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.envs.box2d.car_racing import TRACK_WIDTH
from numpy.typing import NDArray


def _distance_to_centerline(
    position: NDArray[np.float64], centerline: NDArray[np.float64]
) -> float:
    """Return the shortest distance from a point to a closed centerline."""
    starts = centerline
    ends = np.roll(centerline, shift=-1, axis=0)
    segments = ends - starts
    lengths_squared = np.einsum("ij,ij->i", segments, segments)
    valid = lengths_squared > 0.0
    if not np.any(valid):
        raise ValueError("track centerline must contain at least one nonzero segment")

    starts = starts[valid]
    segments = segments[valid]
    lengths_squared = lengths_squared[valid]
    projections = np.einsum("ij,ij->i", position - starts, segments) / lengths_squared
    projections = np.clip(projections, 0.0, 1.0)
    nearest = starts + projections[:, None] * segments
    distances = np.linalg.norm(nearest - position, axis=1)
    return float(np.min(distances))


class OffTrackTerminationWrapper(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        terminate_after: int,
    ) -> None:

        super().__init__(env)
        self.terminate_after = terminate_after
        self._terminate_after_counter = 0
        self._centerline: NDArray[np.float64] | None = None

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Reset the environment and cache its newly generated track centerline.

        Args:
            seed: Optional random seed passed to the environment.
            options: Optional reset options passed to the environment.

        Returns:
            The initial observation and reset information.

        Raises:
            TypeError: If the wrapped environment is not Gymnasium CarRacing.
            RuntimeError: If the environment did not generate a usable track.
        """
        observation, info = self.env.reset(seed=seed, options=options)
        base_env = self.unwrapped
        track = getattr(base_env, "track", None)
        if track is None or len(track) < 2 or getattr(base_env, "car", None) is None:
            raise TypeError(
                "OffTrackTerminationWrapper requires a reset Gymnasium CarRacing environment"
            )

        centerline = np.asarray(
            [(point[2], point[3]) for point in track], dtype=np.float64
        )
        if (
            centerline.ndim != 2
            or centerline.shape[1] != 2
            or not np.isfinite(centerline).all()
        ):
            raise RuntimeError("CarRacing generated an invalid track centerline")
        self._centerline = centerline
        self._terminate_after_counter = 0
        return observation, info

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Step the environment and penalize the car for leaving the road.

        Args:
            action: Action passed through to CarRacing.

        Returns:
            The observation, shaped reward, termination flags, and info. The info
            dictionary includes ``track_lateral_offset`` and ``off_track_penalty``.

        Raises:
            RuntimeError: If called before reset or if the car pose is unavailable.
        """
        observation, reward, terminated, truncated, info = self.env.step(action)
        if "track_lateral_offset" in info:
            normalized_offset = info["track_lateral_offset"]
        else:
            if self._centerline is None:
                raise RuntimeError(
                    "OffTrackTerminationWrapper.step() called before reset()"
                )

            car = getattr(self.unwrapped, "car", None)
            if car is None or getattr(car, "hull", None) is None:
                raise RuntimeError("CarRacing car pose is unavailable")
            position = np.asarray(tuple(car.hull.position), dtype=np.float64)
            distance = _distance_to_centerline(position, self._centerline)
            normalized_offset = min(distance / TRACK_WIDTH, 2.0)
            info["track_lateral_offset"] = normalized_offset
        if normalized_offset > 1.0 and self.terminate_after > 0:
            self._terminate_after_counter += 1
            if self._terminate_after_counter > self.terminate_after:
                terminated = True
                info["off_track_terminated"] = True
        else:
            self._terminate_after_counter = 0
        return observation, reward, terminated, truncated, info
