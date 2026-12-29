import argparse
import os
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from imitation_learning_deep_dive.bc.training import run
from imitation_learning_deep_dive.bc.policy import BCPolicy
from imitation_learning_deep_dive.utils import get_data, get_success_rate, save_loss_curves


DEFAULT_CONFIG = Path(__file__).parent / "configs" / "pick_place.yaml"


def parse_config() -> DictConfig:
    parser = argparse.ArgumentParser(
        description="Train a behavioral cloning policy",
        epilog="Hydra overrides use nested key=value syntax, e.g. training.epochs=50",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to a YAML config file")
    parser.add_argument("--device", dest="training_device", help="Override training.device")
    parser.add_argument("--epochs", type=int, dest="training_epochs")
    parser.add_argument("--batch-size", type=int, dest="training_batch_size")
    parser.add_argument("--lr", type=float, dest="training_lr")
    parser.add_argument("--hidden-dim", type=int, dest="policy_hidden_dim")
    parser.add_argument("--num-layers", type=int, dest="policy_num_hidden_layers")
    parser.add_argument("--num-train-demos", type=int, dest="data_num_train_demos")
    parser.add_argument("--num-val-demos", type=int, dest="data_num_val_demos")
    parser.add_argument("--output-dir", type=Path, dest="output_dir", help="Override output directory for saving models and logs")
    parser.add_argument("--num-eval-episodes", type=int, dest="evaluation_num_episodes")
    args = parser.parse_args()

    config_path = args.config.expanduser().resolve()

    overrides = []
    for argument, value in vars(args).items():
        if not (argument in {"config"} or value is None):
            overrides.append(f"{argument.replace('_', '.', 1)}={value}")

    with initialize_config_dir(config_dir=str(config_path.parent), version_base=None):
        return compose(config_name=config_path.stem, overrides=overrides)


def main(env, cfg: DictConfig) -> None:
    # GET DATA
    train_data, val_data = get_data(
        env,
        num_train_demos=cfg.data.num_train_demos,
        num_eval_demos=cfg.data.num_val_demos,
    )

    # TRAIN
    ## Instantiate Policy
    policy = BCPolicy(
        obs_dim=train_data[0].shape[1],
        act_dim=train_data[1].shape[1],
        hidden_dim=cfg.policy.hidden_dim,
        num_hidden_layers=cfg.policy.num_hidden_layers
    )

    ## Run Training
    print(f"Training BC on {cfg.training.device}...")
    train_losses, val_losses = run(
        policy,
        train_data,
        val_data,
        epochs=cfg.training.epochs,
        batch_size=cfg.training.batch_size,
        lr=cfg.training.lr,
        device=cfg.training.device,
    )

    out_dir = os.path.join(cfg.output_dir, env.name)
    os.makedirs(out_dir, exist_ok=True)

    ## Save Loss Curves
    save_loss_curves(
        train_losses,
        val_losses,
        file_path=os.path.join(out_dir, "bc__loss_curves.png"),
        title_prefix=f"BC {env.name}",
    )

    ## Save Policy Checkpoint
    checkpoint_path = os.path.join(out_dir, "bc.pt")
    torch.save(
        {
            "state_dict": policy.state_dict(),
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
        checkpoint_path,
    )
    print(f"Saved checkpoint to {checkpoint_path}")

    # EVALUATE
    policy.eval()
    print(f"Evaluating BC policy online over {cfg.evaluation.num_episodes} episodes...")
    success_rate, num_instances, elapsed_time = get_success_rate(
        env,
        policy.act,
        num_instances=cfg.evaluation.num_episodes,
        seed_offset=cfg.evaluation.seed_offset,
    )
    print(f"  Success rate: {success_rate:.1f}% over {num_instances} eps in {elapsed_time:.1f}s")


if __name__ == "__main__":
    cfg = parse_config()

    env = instantiate(
        cfg.environment
    )

    main(env, cfg)
