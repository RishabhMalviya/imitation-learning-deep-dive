import argparse
import os

from imitation_learning_deep_dive.rollouts import rollout_one_trajectory
from imitation_learning_deep_dive.utils import render_video, get_success_rate
from imitation_learning_deep_dive.envs import *


parser = argparse.ArgumentParser()
parser.add_argument(
    "--env",
    default="PickPlaceV3Env",
    help="Name of the environment class to be instantiated and tested with the oracle policy",
)


def main(env):
    # Oracle Success Rate Test
    success_rate, num_instances, elapsed_time = get_success_rate(env=env, policy_act_fn=env.oracle.get_action)
    print(f"  Success rate: {success_rate:.1f}% over {num_instances} eps in {elapsed_time:.1f}s")

    # Oracle Rollout for Video
    out_dir = os.path.join("out", env.name)
    os.makedirs(out_dir, exist_ok=True)
    solved, _, frames, _ = rollout_one_trajectory(env, seed=0, policy_act_fn=env.oracle.get_action, render=True)
    out_filepath = os.path.join(out_dir, f"oracle__{'success' if solved else 'failure'}.mp4")
    render_video(frames, out_filepath)


if __name__ == "__main__":
    args = parser.parse_args()

    env_class = globals()[args.env]
    main(env_class(render=True))
