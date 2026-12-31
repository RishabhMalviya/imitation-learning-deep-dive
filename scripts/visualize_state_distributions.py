import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from imitation_learning_deep_dive.envs import (
    CarRacingV3Env,
    LunarLanderContinuousV3Env,
    PickPlaceV3Env,
)
from imitation_learning_deep_dive.stats.mmd import (
    compute_gram_matrices,
    compute_mmd,
    compute_mmd_over_time,
    plot_gram_heatmaps,
    plot_mmd_over_time,
    plot_witness_kde,
    subsample_pair,
)
from imitation_learning_deep_dive.utils import (
    get_eval_rollouts,
    group_observations_by_timestep,
)


ENV_CLASSES = {
    "pick-place-v3": PickPlaceV3Env,
    "lunar-lander-continuous-v3": LunarLanderContinuousV3Env,
    "car-racing-v3": CarRacingV3Env,
}


parser = argparse.ArgumentParser()
parser.add_argument(
    "--env",
    nargs="+",
    default=list(ENV_CLASSES.keys()),
    choices=list(ENV_CLASSES.keys()),
    help="Environment name(s) to analyze (defaults to all environments).",
)
parser.add_argument(
    "--max-samples",
    type=int,
    default=1000,
    help="Max states sampled per distribution for global Gram/KDE plots.",
)


def main(env, max_samples: int = 10_000):
    (oracle_ts, oracle_obs, _), (bc_ts, bc_obs, _), _ = get_eval_rollouts(env)
    out_dir = Path("out") / env.name
    out_dir.mkdir(parents=True, exist_ok=True)

    p_sample, q_sample = subsample_pair(oracle_obs, bc_obs, max_samples=max_samples)
    gram_matrices = compute_gram_matrices(p_sample, q_sample)

    mmd_sq = compute_mmd(p_sample, q_sample, squared=True, gram_matrices=gram_matrices)
    mmd_val = compute_mmd(p_sample, q_sample, squared=False, gram_matrices=gram_matrices)
    print(f"[{env.name}] (n={len(p_sample)}, m={len(q_sample)}) MMD^2={mmd_sq:.6f}, MMD={mmd_val:.6f}")

    plot_gram_heatmaps(
        p_sample,
        q_sample,
        gram_matrices=gram_matrices,
        p_label="Oracle",
        q_label="BC Agent",
        title=f"State Gram Matrices for {env.name}",
        save_path=out_dir / "state_distributions__gram_heatmaps.png",
    )
    plot_witness_kde(
        p_sample,
        q_sample,
        gram_matrices=gram_matrices,
        p_label="Oracle",
        q_label="BC Agent",
        title=f"Witness Score Distributions for {env.name}",
        left_note="more similar to state distribution\nencountered by BC agent",
        right_note="more similar to state distribution\nencountered by experts",
        save_path=out_dir / "state_distributions__witness_kde.png",
    )

    mmd_by_ts = compute_mmd_over_time(
        group_observations_by_timestep(oracle_ts, oracle_obs),
        group_observations_by_timestep(bc_ts, bc_obs),
        squared=False
    )
    plot_mmd_over_time(
        mmd_by_ts,
        squared=False,
        title=f"State Distribution MMD Over Time for {env.name}",
        save_path=out_dir / "state_distributions__mmd_over_time.png",
    )
    plt.close("all")


if __name__ == "__main__":
    args = parser.parse_args()

    for env_name in args.env:
        main(ENV_CLASSES[env_name](render=False), max_samples=args.max_samples)
