import numpy as np
from typing import Dict, List 
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt

from imitation_learning_deep_dive.bc.training import load_policy_checkpoint


def organize_rollouts_by_timestep(timesteps, observations, actions):
    # Organize by timestep
    by_timestep = defaultdict(lambda: {'observations': [], 'known_actions': [], 'queried_actions': []})
    for ts, obs, act in zip(timesteps, observations, actions):
        by_timestep[ts]['observations'].append(obs)
        by_timestep[ts]['known_actions'].append(act)

    return dict(by_timestep)


def compute_action_discrepancies(timesteps, observations, actions, policy_act_fn):

    rollouts_by_timestep = organize_rollouts_by_timestep(timesteps, observations, actions)

    for ts in rollouts_by_timestep:
        rollouts_by_timestep[ts]['queried_actions'] = [policy_act_fn(obs) for obs in rollouts_by_timestep[ts]['observations']]
    
    """Compute the action discrepancy between oracle actions and policy actions."""
    action_discrepancies = {}
    for ts in rollouts_by_timestep:
        known_actions = np.array(rollouts_by_timestep[ts]['known_actions'])
        queried_actions = np.array(rollouts_by_timestep[ts]['queried_actions'])
        action_discrepancies[ts] = [np.sum((oa-pa)**2) for oa,pa in zip(known_actions, queried_actions)]

    return action_discrepancies


#######################
# LINE PLOTS
#######################
def plot_action_discrepancy_over_time(action_discrepancies: Dict[int, List[np.float64]], max_possible_discrepancy=None):
    ts = list(action_discrepancies.keys())
    values = [np.mean(action_discrepancies[t]) for t in ts]

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(ts, values, marker='o')

    if max_possible_discrepancy:
        ax.axhline(max_possible_discrepancy, color="red", linestyle="--", linewidth=2, label="Maximum possible discrepancy")

    ax.set_xlabel('Timestep')
    ax.set_ylabel('Action Discrepancy')
    ax.set_title('Action Discrepancy Over Time')
    ax.grid(True)
    
    return fig, ax


def plot_comparison_action_discrepancy_over_time(oracle_trajs__action_discrepancies: Dict[int, List[np.float64]], bc_agent_trajs__action_discrepancies: Dict[int, List[np.float64]], max_possible_discrepancy=None):
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        list(oracle_trajs__action_discrepancies.keys()),
        [np.mean(discrepancies) for discrepancies in oracle_trajs__action_discrepancies.values()],
        label='Oracle Trajectories'
    )
    ax.plot(
        list(bc_agent_trajs__action_discrepancies.keys())[:max(list(oracle_trajs__action_discrepancies.keys()))],
        [np.mean(discrepancies) for discrepancies in bc_agent_trajs__action_discrepancies.values()][:max(list(oracle_trajs__action_discrepancies.keys()))],
        label='BC Agent Trajectories'
    )
    if max_possible_discrepancy:
        ax.axhline(max_possible_discrepancy, color="red", linestyle="--", linewidth=2, label="Maximum possible discrepancy")

    ax.legend()
    ax.set_xlabel('Timestep')
    ax.set_ylabel('Mean L2Norm(OracleAction, BCAgentAction)')
    ax.set_title('Mean Action Discrepancy at Each Timestep')
    ax.grid(True)

    return fig, ax

#######################
# VIOLIN PLOTS
#######################
def flatten(action_discrepancies):
    return [
        item 
        for sublist in action_discrepancies.values() 
        for item in sublist
    ]


def plot_action_discrepancy_population(action_discrepancies: Dict[int, List[np.float64]], max_possible_discrepancy=None):
    all_action_discrepancies = flatten(action_discrepancies)

    # Add data
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.violinplot(
        all_action_discrepancies,
        showmedians=True,
        showextrema=True,
        quantiles=[0.1, 0.25, 0.5, 0.75, 0.9]
    )

    if max_possible_discrepancy:
        ax.axhline(max_possible_discrepancy, color="red", linestyle="--", linewidth=2, label="Maximum possible discrepancy")

    # Add axes and labels
    ax.set_xticks([1])
    ax.set_xticklabels(["Action discrepancies"])
    ax.set_ylabel("Action Discrepancy")
    ax.set_title("Action Discrepancy Population")
    ax.legend(loc="best")    
    ax.grid(True, axis="y", alpha=0.3)

    return fig, ax


def plot_comparison_action_discrepancy_population(oracle_trajs__action_discrepancies: Dict[int, List[np.float64]], bc_agent_trajs__action_discrepancies: Dict[int, List[np.float64]], max_possible_discrepancy=None):
    fig, ax = plt.subplots(figsize=(8, 5))

    # Add data
    ax.violinplot(
        [flatten(oracle_trajs__action_discrepancies), flatten(bc_agent_trajs__action_discrepancies)],
        showmedians=[True, True],
        showextrema=[True, True],
        quantiles=[
            [0.25, 0.5, 0.75],
            [0.25, 0.5, 0.75]
        ]
    )
    ax.axhline(max_possible_discrepancy, color="red", linestyle="--", linewidth=2, label="Maximum possible discrepancy")

    # Add axes and labels
    ax.set_xticks(range(1,3), labels = [
        "Oracle Trajectories",
        "BC Agent Trajectories"
    ])
    ax.set_ylabel("Action Discrepancies")
    ax.set_title("L2 Norm(OracleAction, BCAgentAction)")
    ax.grid(True, axis="y", alpha=0.3)

    return fig, ax
