"""
LunarLanderContinuous-v3 environment and built-in scripted heuristic oracle.
"""
import numpy as np
import gymnasium as gym
from gymnasium.envs.box2d.lunar_lander import heuristic

from imitation_learning_deep_dive.envs.base_env import BaseEnv


#############################################
# FACTORY FUNCTIONS AND CONSTANTS
#############################################
SUCCESS_RETURN_THRESHOLD = 200.0

def make_lunar_lander_env(render: bool = False):
    """
    Build a LunarLanderContinuous-v3 environment wrapped to record episode return.
    """
    env = gym.make(
        "LunarLanderContinuous-v3",
        render_mode="rgb_array" if render else None,
    )
    return gym.wrappers.RecordEpisodeStatistics(env)


class LunarLanderContinuousV3Oracle:
    """Wrapper around Gymnasium's built-in closed-form LunarLander heuristic."""

    def __init__(self, env):
        self.env = env

    def get_action(self, obs: np.ndarray):
        return heuristic(self.env, obs)


#############################################
# OBSERVATION SPACE
#############################################
"""
Observation layout in LunarLanderContinuous-v3 (https://gymnasium.farama.org/environments/box2d/lunar_lander/):
  [0] x coordinate (horizontal position relative to helipad)
  [1] y coordinate (vertical position relative to helipad)
  [2] vx (horizontal velocity)
  [3] vy (vertical velocity)
  [4] angle (radians)
  [5] angular velocity
  [6] left leg ground contact (0 or 1)
  [7] right leg ground contact (0 or 1)
"""
OBS_DIM = 8

POS = slice(0, 2)
VEL = slice(2, 4)
ANGLE = 4
ANGULAR_VEL = 5
LEFT_LEG_CONTACT = 6
RIGHT_LEG_CONTACT = 7


#############################################
# ACTION SPACE
#############################################
"""
Action space: [main_engine, side_engine], each clipped to [-1.0, 1.0].
- main_engine: [-1, 0] is off; (0, 1] scales thrust from 50% to 100%.
- side_engine: [-1, -0.5] fires left engine; [0.5, 1] fires right engine; (-0.5, 0.5) is off.
"""
ACT_DIM = 2


def _clip_action(action: np.ndarray) -> np.ndarray:
    """Clip the action to the valid range for LunarLanderContinuous-v3."""
    return np.clip(action, -1.0, 1.0)


#############################################
# ENVIRONMENT CLASS
#############################################
class LunarLanderContinuousV3Env(BaseEnv):
    def __init__(self, env=None, oracle=None, render: bool = False):
        self.name = "lunar-lander-continuous-v3"
        env = env if env is not None else make_lunar_lander_env(render=render)
        oracle = oracle if oracle is not None else LunarLanderContinuousV3Oracle(env)

        super().__init__(self.name, env, oracle)

    def _is_success(self, next_obs: np.ndarray, terminated: bool, info: dict) -> bool:
        """Return True iff the lander landed safely inside the viewport with return > 200."""
        unwrapped = self.env.unwrapped
        episode_stats = info.get("episode")
        return bool(
            terminated
            and not unwrapped.game_over
            and abs(next_obs[0]) < 1.0
            and not unwrapped.lander.awake
            and episode_stats is not None
            and float(episode_stats["r"]) > SUCCESS_RETURN_THRESHOLD
        )

    def step(self, action):
        action = _clip_action(action)
        next_obs, reward, terminated, truncated, info = super().step(action)
        info = {**info, "success": int(self._is_success(next_obs, terminated, info))}

        return next_obs, reward, terminated, truncated, info
