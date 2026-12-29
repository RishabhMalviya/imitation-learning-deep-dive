import argparse
import os

import imageio.v2 as imageio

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

parser = argparse.ArgumentParser(
    description="Save the first rendered frame after reset across multiple seeds for each environment."
)
parser.add_argument(
    "--env",
    nargs="+",
    default=list(ENV_CLASSES.keys()),
    choices=list(ENV_CLASSES.keys()),
    help="Environment class name(s) to render (defaults to all environments).",
)
parser.add_argument(
    "--num-seeds",
    type=int,
    default=10,
    help="Number of seeds to render (seeds 0..num_seeds-1).",
)


def main(env_names: list[str], num_seeds: int) -> None:
    for env_name in env_names:
        env = ENV_CLASSES[env_name](render=True)
        out_dir = os.path.join("out", env.name)
        os.makedirs(out_dir, exist_ok=True)

        print(f"Rendering {num_seeds} resets for {env.name} -> {out_dir}/")
        try:
            for seed in range(num_seeds):
                env.reset(seed=seed)
                frame = env.render()
                out_path = os.path.join(out_dir, f"seed_{seed}.png")
                imageio.imwrite(out_path, frame)
        finally:
            env.close()

        print(f"  Saved {num_seeds} images to {out_dir}/")


if __name__ == "__main__":
    args = parser.parse_args()
    main(args.env, args.num_seeds)
