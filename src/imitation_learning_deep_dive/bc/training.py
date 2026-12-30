import re
from importlib import import_module

import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf

from imitation_learning_deep_dive.bc.policy import BCPolicy


def run(policy, train_data, val_data, epochs=100, batch_size=256, lr=1e-3, device="cpu"):
    """
    Train `policy` with MSE on (obs, action) pairs and return per-epoch train and val losses.
    """
    
    policy.to(device)
    _, train_obs, train_act = (torch.as_tensor(x, device=device) for x in train_data)
    _, val_obs, val_act = (torch.as_tensor(x, device=device) for x in val_data)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    train_losses, val_losses = [], []
    for epoch in range(epochs):
        policy.train()
        perm = torch.randperm(len(train_obs), device=device)
        epoch_loss = 0.0
        for start in range(0, len(train_obs), batch_size):
            idx = perm[start:start + batch_size]
            loss = loss_fn(policy(train_obs[idx]), train_act[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(idx)
        train_losses.append(epoch_loss / len(train_obs))

        policy.eval()
        with torch.no_grad():
            val_losses.append(loss_fn(policy(val_obs), val_act).item())

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"  epoch {epoch:4d}  train {train_losses[-1]:.5f}  val {val_losses[-1]:.5f}")

    return train_losses, val_losses


def _get_dims(target_env_class_name: str):
    def _to_snake_case(name: str) -> str:
        # Insert underscore between an acronym and a following capitalized word (e.g., HTTPServer -> HTTP_Server)
        step1 = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
        # Insert underscore between a lowercase letter/digit and an uppercase letter (e.g., totalPrice -> total_Price)
        step2 = re.sub(r"([a-z\d])([A-Z])", r"\1_\2", step1)
        return step2.lower()

    target_env_module_name = 'imitation_learning_deep_dive.envs.' + _to_snake_case(target_env_class_name.split('.')[-1])[:-4]
    env_module = import_module(target_env_module_name)

    return env_module.OBS_DIM, env_module.ACT_DIM


def load_policy_checkpoint(checkpoint_path, device="cpu"):
    """Instantiate the policy described by a checkpoint's config and load it."""
    checkpoint = torch.load(checkpoint_path, map_location=device)

    target_env_class_name = checkpoint['config']['environment']['_target_']  # e.g. value: LunarLanderContinuousV3Env
    obs_dim, act_dim = _get_dims(target_env_class_name)

    policy_config = checkpoint['config']['policy']
    hidden_dim = policy_config['hidden_dim']
    num_hidden_layers = policy_config['num_hidden_layers']

    policy = BCPolicy(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dim=hidden_dim,
        num_hidden_layers=num_hidden_layers
    )

    policy.to(device)
    policy.load_state_dict(checkpoint["state_dict"])

    return policy


def save_policy_checkpoint(policy, checkpoint_path, cfg: DictConfig):
    torch.save(
        {
            "state_dict": policy.state_dict(),
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
        checkpoint_path,
    )
    print(f"Saved checkpoint to {checkpoint_path}")