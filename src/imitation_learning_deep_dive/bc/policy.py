import numpy as np
import torch
import torch.nn as nn


class BCPolicy(nn.Module):
    """MLP mapping (normalized) observations to actions."""
    def __init__(self, obs_dim, act_dim, hidden_dim=256, num_hidden_layers=2):
        super().__init__()

        layers = []
        # Input
        layers += [nn.LayerNorm(normalized_shape=(1,obs_dim)), nn.Linear(obs_dim, hidden_dim), nn.ReLU()]
        # Hidden
        for _ in range(num_hidden_layers): layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        # Output
        layers.append(nn.Linear(hidden_dim, act_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, obs):
        return self.net(obs)

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        """Numpy-in, numpy-out action for use as a rollout policy."""
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)

        return self.forward(obs_tensor).squeeze(0).cpu().numpy().astype(np.float64)