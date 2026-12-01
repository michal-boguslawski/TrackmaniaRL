import gymnasium as gym
import numpy as np


class PowerActionPenaltyWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, power_penalty: list[float] | float = 0.0):
        super().__init__(env)
        self.power_penalty = np.asarray(power_penalty, dtype=np.float32)

    def step(self, action: np.ndarray[np.float32]):
        obs, reward, terminated, truncated, info = self.env.step(
            action
        )  # action passed through unmodified
        action = np.asarray(action, dtype=np.float32)
        penalty = float(((action**2) * self.power_penalty).sum())
        info = dict(info)
        info["power_action_penalty"] = penalty  # for debugging/episode stats
        return obs, reward - penalty, terminated, truncated, info
