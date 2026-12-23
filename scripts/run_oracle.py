from imitation_learning_deep_dive.rollouts import rollout_one_trajectory
from imitation_learning_deep_dive.utils import render_video, get_success_rate


def main(env):
    # Oracle Success Rate Test
    success_rate, num_instances, elapsed_time = get_success_rate(env=env, policy_act_fn=env.oracle.get_action)
    print(f"  Success rate: {success_rate:.0%} over {num_instances} eps in {elapsed_time:.1f}s")

    # Oracle Rollout for Video
    solved, _, frames, _ = rollout_one_trajectory(env, seed=0, policy_act_fn=env.oracle.get_action, render=True)
    out_filepath = f"out/oracle_{env.name}_{solved}.mp4"
    render_video(frames, solved, out_filepath)
