"""Shared imitation-policy model + save/load (so env, trainer, and demos agree)."""
import torch
import torch.nn as nn


class BCPolicy(nn.Module):
    """obs -> normalized joint targets in [-1, 1]."""
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim), nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)


class DeployBC(nn.Module):
    """Bakes in observation normalization so it runs on raw observations."""
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.policy = BCPolicy(obs_dim, act_dim, hidden)
        self.register_buffer("mean", torch.zeros(1, obs_dim))
        self.register_buffer("std", torch.ones(1, obs_dim))

    def forward(self, x):
        return self.policy((x - self.mean) / self.std)


def save_bc(model, obs_dim, act_dim, hidden, path):
    torch.save({"state": model.state_dict(), "obs_dim": obs_dim,
                "act_dim": act_dim, "hidden": hidden}, path)


def load_bc(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = DeployBC(ck["obs_dim"], ck["act_dim"], ck["hidden"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m
