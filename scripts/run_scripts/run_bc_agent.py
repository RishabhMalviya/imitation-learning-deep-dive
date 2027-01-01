import argparse
import os

from imitation_learning_deep_dive.rollouts import rollout_one_trajectory
from imitation_learning_deep_dive.utils import render_video, get_success_rate
from imitation_learning_deep_dive.bc.training import load_policy_checkpoint
from imitation_learning_deep_dive.envs import (
    CarRacingV3Env,
    LunarLanderContinuousV3Env,
    PickPlaceV3Env,
)


ENV_CLASSES = {
    "PickPlaceV3Env": PickPlaceV3Env,
    "LunarLanderContinuousV3Env": LunarLanderContinuousV3Env,
    "CarRacingV3Env": CarRacingV3Env,
}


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
    bc_policy = load_policy_checkpoint(f'out/{env.name}/bc.pt')
    bc_policy.eval()

    # BC Agent Success Rate Test
    success_rate, num_instances, elapsed_time = get_success_rate(env=env, policy_act_fn=bc_policy.act)
    print(f"  BC Agent Success rate: {success_rate:.1f}% over {num_instances} eps in {elapsed_time:.1f}s")

    # BC Agent Rollout for Video
    out_dir = os.path.join("out", env.name)
    os.makedirs(out_dir, exist_ok=True)
    solved, _, frames, _ = rollout_one_trajectory(env, seed=0, policy_act_fn=bc_policy.act, render=True)
    out_filepath = os.path.join(out_dir, f"bc_agent__{'success' if solved else 'failure'}.mp4")
    render_video(frames, out_filepath)


if __name__ == "__main__":
    args = parser.parse_args()

    for env_name in args.env:
        env_class = ENV_CLASSES[env_name]
        main(env_class(render=True))
