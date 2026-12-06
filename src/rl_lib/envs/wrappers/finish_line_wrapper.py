
import gymnasium as gym
import numpy as np


class FinishLineWrapper(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        radius: float = 15.0,
        extra_steps: int = 0,
    ):
        super().__init__(env)
        self.radius = radius
        self.extra_steps = extra_steps
        self.start_position = None
        self.left_start = False
        self.finish_steps = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        car = getattr(self.unwrapped, "car")
        self.start_position = np.array(
            car.hull.position
        )
        self.left_start = False
        self.finish_steps = None

        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        if terminated or truncated:
            return obs, reward, terminated, truncated, info

        if self.finish_steps is not None:
            self.finish_steps += 1

            if self.finish_steps >= self.extra_steps:
                terminated = True
                info = {**info, "finish_line_crossed": True}

        else:
            car = getattr(self.unwrapped, "car")
            car_position = np.array(car.hull.position)
            distance = np.linalg.norm(car_position - self.start_position)

            if distance > self.radius:
                self.left_start = True

            if self.left_start and distance <= self.radius:
                self.finish_steps = 0

        return obs, reward, terminated, truncated, info
