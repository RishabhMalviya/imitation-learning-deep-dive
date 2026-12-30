import argparse
import os

from imitation_learning_deep_dive.bc.training import load_policy_checkpoint
from imitation_learning_deep_dive.envs import (
    CarRacingV3Env,
    LunarLanderContinuousV3Env,
    PickPlaceV3Env,
)
from imitation_learning_deep_dive.rollouts import rollout_one_trajectory
from imitation_learning_deep_dive.utils import render_video


ENV_CLASSES = {
    "PickPlaceV3Env": PickPlaceV3Env,
    "LunarLanderContinuousV3Env": LunarLanderContinuousV3Env,
    "CarRacingV3Env": CarRacingV3Env,
}

START_SEED = 127858324
NUM_FAILURES = 10


parser = argparse.ArgumentParser()
parser.add_argument(
    "--env",
    nargs="+",
    default=list(ENV_CLASSES.keys()),
    choices=list(ENV_CLASSES.keys()),
    help="Environment class name(s) to render (defaults to all environments).",
)


def main(env):
    # Load Policy
    bc_policy = load_policy_checkpoint(f"out/{env.name}/bc.pt")
    bc_policy.eval()

    out_dir = os.path.join("out", env.name, "bc_agent_failures")
    os.makedirs(out_dir, exist_ok=True)

    # Rollout until NUM_FAILURES failures are recorded
    num_failures = 0
    seed = START_SEED
    while num_failures < NUM_FAILURES and seed < START_SEED + 1_0000:
        solved, _, frames, _ = rollout_one_trajectory(
            env, seed=seed, policy_act_fn=bc_policy.act, render=True
        )
        if not solved:
            num_failures += 1
            out_filepath = os.path.join(out_dir, f"{seed}.mp4")
            render_video(frames, out_filepath)
            print(f"  [{env.name}] Recorded failure {num_failures}/{NUM_FAILURES} (seed={seed})")
        seed += 1


if __name__ == "__main__":
    args = parser.parse_args()

    for env_name in args.env:
        env_class = ENV_CLASSES[env_name]
        main(env_class(render=True))
