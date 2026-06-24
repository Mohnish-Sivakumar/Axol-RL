"""
Step 2: train the IMITATION POLICY by behavior cloning.

A small neural net learns to copy the expert's demos: given the observation,
output the same joint targets the expert chose.  This is exactly how Almond's
imitation learning works -- only here the "expert" is our scripted controller
instead of a human teleoperator.

  python train_bc.py        # reads demos.npz, writes bc_policy.pt
"""
import numpy as np
import torch
import torch.nn as nn

from bc_model import DeployBC, save_bc


def main():
    data = np.load("demos.npz")
    obs = torch.as_tensor(data["obs"], dtype=torch.float32)
    act = torch.as_tensor(data["act"], dtype=torch.float32)
    n, obs_dim = obs.shape
    act_dim = act.shape[1]
    hidden = 256
    print(f"Training on {n} samples (obs {obs_dim} -> act {act_dim})")

    obs_mean = obs.mean(0, keepdim=True)
    obs_std = obs.std(0, keepdim=True) + 1e-6

    model = DeployBC(obs_dim, act_dim, hidden)
    model.mean.copy_(obs_mean)
    model.std.copy_(obs_std)

    opt = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    idx = torch.randperm(n)
    obs, act = obs[idx], act[idx]
    n_val = n // 10
    tr_o, tr_a = obs[n_val:], act[n_val:]
    va_o, va_a = obs[:n_val], act[:n_val]

    batch = 256
    for epoch in range(60):
        perm = torch.randperm(tr_o.shape[0])
        for i in range(0, tr_o.shape[0], batch):
            b = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(tr_o[b]), tr_a[b])
            loss.backward()
            opt.step()
        if (epoch + 1) % 10 == 0:
            with torch.no_grad():
                vl = loss_fn(model(va_o), va_a).item()
            print(f"  epoch {epoch+1:3d}  val MSE {vl:.5f}", flush=True)

    save_bc(model, obs_dim, act_dim, hidden, "bc_policy.pt")
    print("Saved bc_policy.pt (imitation policy, obs normalization baked in)")


if __name__ == "__main__":
    main()
