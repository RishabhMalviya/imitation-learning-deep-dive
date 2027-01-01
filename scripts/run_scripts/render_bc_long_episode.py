"""One-off: render the first cached BC agent eval episode on Lunar Lander longer than MIN_TIMESTEPS."""
import os

import numpy as np
import torch

from imitation_learning_deep_dive.rollouts import rollout_one_trajectory
from imitation_learning_deep_dive.utils import render_video
from imitation_learning_deep_dive.bc.training import load_policy_checkpoint
from imitation_learning_deep_dive.envs import LunarLanderContinuousV3Env


MIN_TIMESTEPS = 800
EVAL_SEED_OFFSET = 12342  # must match `get_eval_rollouts`, which generated the cached rollouts


def main(env):
    rollouts = torch.load(f"data/{env.name}/bc_agent__eval_rollouts.pt", map_location="cpu", weights_only=False)
    timesteps = rollouts["transitions"]["timesteps"]

    # Timesteps restart at 1 for each episode, and episode i was rolled out with seed EVAL_SEED_OFFSET + i
    starts = np.flatnonzero(timesteps == 1)
    lengths = np.diff(np.append(starts, len(timesteps)))
    long_episodes = np.flatnonzero(lengths > MIN_TIMESTEPS)
    if long_episodes.size == 0:
        raise SystemExit(f"No episode longer than {MIN_TIMESTEPS} timesteps (longest: {lengths.max()})")

    episode = int(long_episodes[0])
    seed = EVAL_SEED_OFFSET + episode

    # Load Policy
    bc_policy = load_policy_checkpoint(f"out/{env.name}/bc.pt")
    bc_policy.eval()

    solved, num_timesteps, frames, _ = rollout_one_trajectory(env, seed=seed, policy_act_fn=bc_policy.act, render=True)
    print(f"Episode {episode} (seed={seed}): cached length {lengths[episode]}, replayed length {num_timesteps}, solved={solved}")

    out_dir = os.path.join("out", env.name)
    os.makedirs(out_dir, exist_ok=True)
    render_video(frames, os.path.join(out_dir, "bc_agent__looong_episode.mp4"))


if __name__ == "__main__":
    main(LunarLanderContinuousV3Env(render=True))
