# Bimanual Wave 3 Folder

This folder is an isolated copy of the Wave 3 bimanual PyBullet demo. It is
separate from the top-level AxolRL files and from the existing `rl/` folder.

## Included

- `axol_env.py` - Wave 2 single-arm compatibility plus Wave 3 bimanual env.
- `run_demo.py` - PyBullet GUI runner. Use `--bimanual` for Wave 3.
- `smoke_test.py` - Headless checks for single-arm and bimanual modes.
- `train_ppo.py` - Wave 2 residual PPO trainer.
- `ppo_axol.zip` - Existing Wave 2 residual PPO checkpoint.
- `requirements.txt` - Python dependencies.
- `assets/` - Axol URDF and all mesh files needed by PyBullet.
- `README.md`, `WAVE2_GUIDE.md`, `WAVE3_GUIDE.md` - usage and implementation notes.

## Quick Run

```bash
cd /Users/mohnishsivakumar/AXOLRL/bimanual
source ../.venv/bin/activate
python run_demo.py --bimanual --episodes 5 --slow 0.08
```

## Notes

Wave 3 bimanual mode is scripted by default. Running with `--bimanual --policy
ppo_axol.zip` reuses the Wave 2 residual PPO per arm as a small residual, but it
is not a separately trained 14-action Wave 3 PPO policy.
