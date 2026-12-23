import os

import torch
import matplotlib.pyplot as plt

from imitation_learning_deep_dive.bc import training
from imitation_learning_deep_dive.bc.policy import BCPolicy
from imitation_learning_deep_dive.utils import get_data, get_success_rate, save_loss_curves


# Data Hyperparameters
NUM_TRAIN_DEMOS = 25
NUM_VAL_DEMOS = 5
NUM_EVAL_EPISODES = 10

# Training Hyperparameters
EPOCHS = 100
BATCH_SIZE = 256
LR = 1e-3

# Neural Network Architecture
HIDDEN_DIM = 32
NUM_LAYERS = 2


def main(env, device):
    # GET DATA
    train_data, val_data = get_data(env)

    # TRAIN
    ## Instantiate Policy
    policy = BCPolicy(obs_dim=train_data[0].shape[1], hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS)

    ## Run Training
    print(f"Training BC on {device}...")
    train_losses, val_losses = training.run(
        policy, 
        train_data, val_data, 
        epochs=EPOCHS, 
        batch_size=BATCH_SIZE,
        lr=LR, 
        device=device
    )

    ## Save Loss Curves
    os.makedirs("out", exist_ok=True)
    save_loss_curves(train_losses, val_losses, file_path=f'out/bc_{env.name}_loss_curves.png', title_prefix=f'BC {env.name}')

    ## Save Checkpoint
    policy.to("cpu").eval()
    checkpoint_path = f"out/bc_{env.name}.pt"
    torch.save(
        {
            "state_dict": policy.state_dict(),
            "config": {"env": env.name, "hidden_dim": HIDDEN_DIM, "num_layers": NUM_LAYERS},
        },
        checkpoint_path
    )
    print(f"Saved checkpoint to {checkpoint_path}")


    # EVALUATE
    print(f"Evaluating BC policy online over {NUM_EVAL_EPISODES} episodes...")
    success_rate, num_instances, elapsed_time = get_success_rate(env, policy.act, num_instances=NUM_EVAL_EPISODES, seed_offset=10_000)
    print(f"  Success rate: {success_rate:.1f}% over {num_instances} eps in {elapsed_time:.1f}s")


if __name__ == "__main__":
    # TODO: accept all arguments at the top from ArgumentParser 

    pass
