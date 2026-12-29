import os
from time import perf_counter
from typing import Tuple

import imageio
import numpy as np
import matplotlib.pyplot as plt

from imitation_learning_deep_dive.envs.base_env import BaseEnv
from imitation_learning_deep_dive.rollouts import get_oracle_demos, rollout_one_trajectory


def render_video(frames, out_filepath):
    print(f"\n  Saving rendered video to {out_filepath}")
    imageio.mimsave(out_filepath, frames, fps=15, macro_block_size=1)
    print(f"  Saved rendered video to {out_filepath}")


def get_data(env: BaseEnv, num_train_demos: int, num_eval_demos: int) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    os.makedirs("data", exist_ok=True)
    os.makedirs(f"data/{env.name}", exist_ok=True)

    print(f"Collecting {num_train_demos} train + {num_eval_demos} val oracle demos on {env.name}...")
    train_data = get_oracle_demos(
        env, num_rollouts=num_train_demos, seed_offset=0, file_path=f"data/{env.name}/oracle__train_demos.pt"
    )
    val_data = get_oracle_demos(
        env, num_rollouts=num_eval_demos, seed_offset=1_000, file_path=f"data/{env.name}/oracle__val_demos.pt"
    )
    print(f"  {len(train_data[0])} train / {len(val_data[0])} val transitions")

    return train_data, val_data


def get_success_rate(env, policy_act_fn, num_instances=10, seed_offset=0):
    """Roll out `policy` on `num_instances` seeded instances of `env` and return the success rate."""
    successes = []

    t0 = perf_counter()
    for i in range(num_instances):
        print(f"Running instance {i} of {num_instances} for calculating success rate...")
        successes.append(rollout_one_trajectory(env, seed=seed_offset + i, policy_act_fn=policy_act_fn)[0])
        print(f'{"SUCCESS!" if successes[-1] else "FAILURE..."}')
    t1 = perf_counter()

    success_rate_percentage = np.mean(successes)*100.0

    return success_rate_percentage, num_instances, t1 - t0


def save_loss_curves(train_losses, val_losses, file_path, title_prefix):
    fig, ax = plt.subplots()
    ax.plot(train_losses, label="Train")
    ax.plot(val_losses, label="Val")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss")
    ax.set_title(f"{title_prefix} Loss Curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(file_path)
    plt.close(fig)

