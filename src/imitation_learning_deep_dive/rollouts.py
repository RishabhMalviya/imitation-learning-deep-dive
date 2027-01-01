import os
from typing import TypedDict, Tuple, Optional

import torch
import numpy as np

from imitation_learning_deep_dive.envs.base_env import BaseEnv


######################################
# Data Classes (For Disk Save/Load)
######################################
class TransitionsDict(TypedDict):
    timesteps: np.ndarray
    observations: np.ndarray
    actions: np.ndarray

class RolloutsDict(TypedDict):
    num_trajectories: int
    transitions: TransitionsDict


###################################
# Utility Functions
###################################
def _load_rollouts(file_path, num_rollouts) -> Optional[RolloutsDict]:
    if os.path.exists(file_path):
        print(f"Loading rollouts from {file_path}")
        rollouts = torch.load(file_path, map_location="cpu", weights_only=False)

        if rollouts and rollouts.get('num_trajectories', -100) == num_rollouts:
            return rollouts
        else:
            found = rollouts.get('num_trajectories') if isinstance(rollouts, dict) else None
            print(f"  Expected {num_rollouts} rollouts but found {found} in {file_path}")
            return None
    else:
        print(f"  No existing rollouts found at {file_path}, generating new rollouts.")    
        return None


def _save_rollouts(num_rollouts, timesteps, observations, actions, file_path) -> RolloutsDict:
    rollouts: RolloutsDict = {
        'num_trajectories': num_rollouts,
        'transitions': {
            'timesteps': np.asarray(timesteps, dtype=np.int32),
            'observations': np.asarray(observations, dtype=np.float32),
            'actions': np.asarray(actions, dtype=np.float32)
        }
    }
    torch.save(rollouts, file_path)
    print(f"Saved rollouts to {file_path}")

    return rollouts


###################################
# Public Interface
###################################
def rollout_one_trajectory(env, seed, policy_act_fn, render=False):
    obs = env.reset(seed=seed)
    obs = obs.copy()

    trajectory = {
        "timestep": [],
        "obs": [],
        "actions": [],
        "next_obs": [],
        "rewards": [],
        "terminated": [],
        "truncated": [],
        "infos": [],
    }

    t, frames, solved = 0, [], False
    terminated, truncated = False, False
    while not (terminated or truncated):
        t += 1

        action = policy_act_fn(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)

        trajectory["timestep"].append(t)
        trajectory["obs"].append(obs.copy())
        trajectory["actions"].append(np.array(action, copy=True))
        trajectory["rewards"].append(reward)
        trajectory["next_obs"].append(next_obs.copy())
        trajectory["terminated"].append(terminated)
        trajectory["truncated"].append(truncated)
        trajectory["infos"].append(info.copy())

        obs = next_obs.copy()

        if render:
            frames.append(env.render())

        if int(info.get("success", 0)) == 1:
            solved = True
            break

    env.close()

    return solved, t, frames, trajectory


def get_rollouts(env: BaseEnv, policy_act_fn, num_rollouts, seed_offset, file_path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # LOAD EXISTING
    rollouts = _load_rollouts(file_path, num_rollouts)
    if rollouts is not None:
        return rollouts['transitions']['timesteps'], rollouts['transitions']['observations'], rollouts['transitions']['actions']
    
    # COLLECT NEW
    print(f'Generating {num_rollouts} new rollouts...')
    timesteps, observations, actions = [], [], []
    ## Generate New Rollouts
    for i in range(num_rollouts):
        _, _, _, trajectory = rollout_one_trajectory(env=env, seed=seed_offset + i, policy_act_fn=policy_act_fn)
        timesteps.extend(trajectory["timestep"])
        observations.extend(trajectory["obs"])
        actions.extend(trajectory["actions"])

    ## Save New Rollouts
    new_rollouts = _save_rollouts(num_rollouts, timesteps, observations, actions, file_path)

    return new_rollouts['transitions']['timesteps'], new_rollouts['transitions']['observations'], new_rollouts['transitions']['actions']


def get_oracle_demos(env: BaseEnv, num_rollouts, seed_offset, file_path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # LOAD EXISTING
    rollouts = _load_rollouts(file_path, num_rollouts)
    if rollouts is not None:
        return rollouts['transitions']['timesteps'], rollouts['transitions']['observations'], rollouts['transitions']['actions']

    # COLLECT NEW
    print(f'Generating {num_rollouts} new demos...')
    timesteps, observations, actions = [], [], []
    ## Generate Successful Trajectories
    num_successful, seed_offset = 0, seed_offset
    while num_successful < num_rollouts:
        solved, _, _, trajectory = rollout_one_trajectory(env=env, seed=seed_offset, policy_act_fn=env.oracle.get_action)
        if solved:
            timesteps.extend(trajectory["timestep"])
            observations.extend(trajectory["obs"])
            actions.extend(trajectory["actions"])
            num_successful += 1
        else:
            print(f"  Oracle failed on seed {seed_offset}; skipping demo")
        seed_offset += 1

    ## Save New Rollouts
    new_rollouts = _save_rollouts(num_rollouts, timesteps, observations, actions, file_path)
    
    return new_rollouts['transitions']['timesteps'], new_rollouts['transitions']['observations'], new_rollouts['transitions']['actions']
