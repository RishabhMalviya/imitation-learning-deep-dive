import os

import torch
import numpy as np

from imitation_learning_deep_dive.envs import BaseEnv


def rollout_one_trajectory(env, seed, policy_act_fn, render=False):
    """Roll out `policy` (a callable mapping an observation to an action) for one episode."""
    obs, _ = env.reset(seed=seed)
    obs = obs.copy()

    trajectory = {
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

        trajectory["obs"].append(obs.copy())
        trajectory["actions"].append(np.array(action, copy=True))
        trajectory["rewards"].append(reward)
        trajectory["next_obs"].append(next_obs.copy())
        trajectory["terminated"].append(terminated)
        trajectory["truncated"].append(truncated)
        trajectory["infos"].append(info.copy())

        obs = next_obs

        if render:
            frames.append(np.rot90(np.rot90(env.render())))

        if int(info.get("success", 0)) == 1:
            solved = True
            break

    env.close()

    return solved, t, frames, trajectory


def get_oracle_rollouts(env: BaseEnv, num_rollouts, seed_offset, file_path):
    if os.path.exists(file_path):
        print(f"Loading demos from {file_path}")

        return torch.load(file_path, map_location="cpu", weights_only=False)
    else:
        obs, actions = [], []

        for i in range(num_rollouts):
            solved, _, _, trajectory = rollout_one_trajectory(env=env, seed=seed_offset + i, policy_act_fn=env.oracle.get_action)
            if not solved:
                print(f"  Oracle failed on seed {seed_offset + i}; skipping demo")
                continue
            obs.extend(trajectory["obs"])
            actions.extend(trajectory["actions"])

        demos = (np.asarray(obs, dtype=np.float32), np.asarray(actions, dtype=np.float32))

        torch.save(demos, file_path)
        print(f"Saved demos to {file_path}")

        return demos
    