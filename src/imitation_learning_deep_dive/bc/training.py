import torch
import torch.nn as nn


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
