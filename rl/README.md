# AXOL RL Demo Bundle

This folder contains the local RL/imitation experiment files extracted from the
larger scratch workspace.

## Main demos

Honest PPO-only RL before/after:

```bash
python demo_rl_before_after.py
```

After-only PPO RL:

```bash
python demo_rl_after_only.py
```

Cleaner adapted-policy demo that used expert-refresh behavior cloning, not pure
RL:

```bash
python demo_after_only.py
```

## Important checkpoints

- `policies/imitation_rl_demo.zip` - left-only imitation baseline for the honest RL demo.
- `policies/finetuned_rl_demo.zip` - best current PPO-only RL checkpoint.
- `policies/finetuned_rl_demo_v2.zip` - requested v2 PPO checkpoint copy.
- `policies/finetuned_demo.zip` - cleaner expert-refresh adapted checkpoint; useful for
  visuals, but do not present it as pure RL.

## Important stats/data

- `data/obs_stats_demo.npz` - required for randomized cube/bin policies.
- `data/obs_stats.npz` - fixed-bin stats.
- `data/demos_leftonly.npz` / `data/bc_policy_leftonly.pt` - left-only imitation source.

## Core code

- `axol_env.py` - PyBullet pick/place environment.
- `rewards.py` - reward shaping.
- `finetune_true.py` - PPO warm-start/fine-tune trainer.
- `bc_model.py` - imitation policy network.
- `assets/axol.urdf` and `assets/meshes/` - local robot model assets.

## Notes

The pure-RL checkpoint is honest but not perfect. The strongest current pure RL
story is:

- before (`policies/imitation_rl_demo.zip`) fails selected randomized cube/bin seeds
- after (`policies/finetuned_rl_demo.zip`) succeeds on selected seeds after PPO training

The expert-refresh checkpoint is cleaner visually, but it used additional
scripted expert examples and should not be described as pure RL.
