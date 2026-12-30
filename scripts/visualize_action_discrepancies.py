import argparse
from pathlib import Path

import torch
import numpy as np

from imitation_learning_deep_dive.rollouts import get_rollouts
from imitation_learning_deep_dive.bc.training import load_policy_checkpoint
from imitation_learning_deep_dive.stats.action_discrepancy import (
    compute_action_discrepancies,
    plot_comparison_action_discrepancy_over_time,
    plot_comparison_action_discrepancy_population
)
from imitation_learning_deep_dive.envs import (
    CarRacingV3Env,
    LunarLanderContinuousV3Env,
    PickPlaceV3Env,
)


ENV_CLASSES = {
    "pick-place-v3": PickPlaceV3Env,
    "lunar-lander-continuous-v3": LunarLanderContinuousV3Env,
    "car-racing-v3": CarRacingV3Env,
}

MAX_POSSIBLE_DISCREPANCIES = {
    "pick-place-v3": 16.0,
    "lunar-lander-continuous-v3": 8.0,
    "car-racing-v3": 6.0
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
    # GET ROLLOUTS
    ## Oracle Rollouts
    oracle_rollouts = get_rollouts(
        env, policy_act_fn=env.oracle.get_action, num_rollouts=100, seed_offset=12342, file_path=f'data/{env.name}/oracle__eval_rollouts.pt'
    )
    ## BC Agent Rollouts
    bc_policy = load_policy_checkpoint(f'out/{env.name}/bc.pt')
    bc_policy.eval()
    bc_agent_rollouts = get_rollouts(
        env, policy_act_fn=bc_policy.act, num_rollouts=100, seed_offset=12342, file_path=f'data/{env.name}/bc_agent__eval_rollouts.pt'
    )

    # CALCULATE ACTION DISCREPANCIES
    ## Action Discrepancies on Oracle Trajectories
    timesteps, observations, actions = oracle_rollouts
    oracle_trajs__action_discrepancies = compute_action_discrepancies(timesteps, observations, actions, bc_policy.act)
    ## Action Discrepancies on BC Agent Trajectories
    timesteps, observations, actions = bc_agent_rollouts
    bc_agent_trajs__action_discrepancies = compute_action_discrepancies(timesteps, observations, actions, env.oracle.get_action)


    # VISUALIZE ACTION DISCREPANCIES
    fig, ax = plot_comparison_action_discrepancy_over_time(
        oracle_trajs__action_discrepancies,
        bc_agent_trajs__action_discrepancies
    )
    ax.set_title(f"Action Discrepancies at Each Timestep for {env.name}")
    fig.savefig(f'out/{env.name}/action_discrepancies__line_plot.png')

    fig, ax = plot_comparison_action_discrepancy_population(
        oracle_trajs__action_discrepancies,
        bc_agent_trajs__action_discrepancies,
        max_possible_discrepancy=MAX_POSSIBLE_DISCREPANCIES[env.name]
    )
    ax.set_title(f"Action Discrepancies for {env.name}")
    fig.savefig(f'out/{env.name}/action_discrepancies__violin_plot.png')


if __name__ == "__main__":
    args = parser.parse_args()

    for env_name in args.env:
        env_class = ENV_CLASSES[env_name]
        main(env_class(render=True))
