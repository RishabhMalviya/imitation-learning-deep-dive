from time import perf_counter

from imitation_learning_deep_dive.envs import TASK, oracle_for
from imitation_learning_deep_dive.evaluation import get_success_rate
from imitation_learning_deep_dive.rollouts import oracle_rollout
from imitation_learning_deep_dive.visualizations import visualize_behaviour
from imitation_learning_deep_dive.visualizations import render_video



if __name__ == "__main__":
    # Oracle Success Rate Test
    success_rate, num_instances, elapsed_time = get_success_rate(TASK, oracle_for(TASK).get_action)
    print(f"  Success rate: {success_rate:.0%} over {num_instances} eps in {elapsed_time:.1f}s")

    # Oracle Rollout for Video
    solved, _, frames, _ = oracle_rollout(TASK, seed=0, render=True)

    out_filepath = f"out/oracle_{TASK.split('-v3')[0].replace('-', '_')}_{solved}.mp4"
    render_video(frames, solved, out_filepath)

    # Visualize Oracle Behaviour
    visualize_behaviour(oracle_rollout(TASK, seed=0, return_trajectory=True)[-1], TASK, "oracle")
