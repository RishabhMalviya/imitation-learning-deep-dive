"""Record seeds on which the BC agent fails but the oracle succeeds."""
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
MAX_SEEDS = 1_000
NUM_CASES = 10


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

    out_dir = os.path.join("out", env.name, "bc_failures_oracle_successes")
    os.makedirs(out_dir, exist_ok=True)

    # Try up to MAX_SEEDS seeds until NUM_CASES cases are recorded
    num_cases = 0
    for seed in range(START_SEED, START_SEED + MAX_SEEDS):
        bc_solved, _, bc_frames, _ = rollout_one_trajectory(
            env, seed=seed, policy_act_fn=bc_policy.act, render=True
        )
        if bc_solved:
            continue

        oracle_solved, _, oracle_frames, _ = rollout_one_trajectory(
            env, seed=seed, policy_act_fn=env.oracle.get_action, render=True
        )
        if not oracle_solved:
            continue

        num_cases += 1
        render_video(bc_frames, os.path.join(out_dir, f"{seed}__bc_agent.mp4"))
        render_video(oracle_frames, os.path.join(out_dir, f"{seed}__oracle.mp4"))
        print(f"  [{env.name}] Recorded case {num_cases}/{NUM_CASES} (seed={seed})")

        if num_cases == NUM_CASES:
            break
    else:
        print(f"  [{env.name}] Stopped after {MAX_SEEDS} seeds with {num_cases}/{NUM_CASES} cases")


if __name__ == "__main__":
    args = parser.parse_args()

    for env_name in args.env:
        env_class = ENV_CLASSES[env_name]
        main(env_class(render=True))
