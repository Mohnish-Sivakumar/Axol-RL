# AxolRLFineTuner

This folder is the first pass at turning the v2 imitation-to-RL experiment into
a reusable module.

The current repo already has the working pieces:

- `axol_env.py` for the PyBullet task environment
- `collect_demos.py` and `train_bc.py` for imitation learning
- `finetune_true.py` for PPO fine-tuning
- `after.py` for the v2 GUI demo
- `finetuned_points.zip` and `obs_stats_points.npz` for the current v2 runtime

`AxolRLFineTuner/` wraps those pieces behind a cleaner API.

## Intended API

```python
from AxolRLFineTuner import AxolRLFineTuner

tuner = AxolRLFineTuner()

# Evaluate the current v2 policy on held-out seeds.
result = tuner.evaluate()
print(result.successes, result.episodes)

# Run the GUI demo.
tuner.run_gui_demo()

# Start PPO fine-tuning using structured defaults.
tuner.fine_tune()
```

## Files

| File | Purpose |
|---|---|
| `config.py` | Dataclass configs for runtime files and PPO training defaults. |
| `fine_tuner.py` | Main `AxolRLFineTuner` class. |
| `env_wrappers.py` | Helpers for building Axol PyBullet envs and vector envs. |
| `rewards.py` | Reward registry facade. |
| `evaluators.py` | Deterministic held-out seed evaluation. |
| `checkpoints.py` | PPO checkpoint load/save/runtime validation helpers. |
| `demos.py` | Small CLI around the class. |

## CLI

From the repo root:

```bash
source .venv/bin/activate
python -m AxolRLFineTuner.demos evaluate
python -m AxolRLFineTuner.demos gui
python -m AxolRLFineTuner.demos train --timesteps 20000 --n-envs 6
```

## Current Scope

This is a wrapper around the current v2 implementation, not a complete rewrite.
That is intentional. It keeps the working demo stable while creating a cleaner
place to move the RL code over time.

The next step would be to move the PPO trainer internals out of
`finetune_true.py` and into this package directly.
