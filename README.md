# Axol RL

This repository contains PyBullet experiments for the Almond Axol robot model.
It has two main parts:

1. `after.py` / root v2 demo: a single-arm pick-and-place policy that starts from imitation learning and is then fine-tuned with reinforcement learning.
2. `bimanual/`: a two-arm table demo with a scripted suction controller and support for residual PPO.

The repo also includes a local copy of the upstream Axol SDK in `axol/` for reference.

## Screenshots

| V2 single-arm policy | V2 held-out placement |
|---|---|
| <img src="docs/images/v2-place-front.png" width="360" alt="Axol right arm placing a red cube into a green bin"> | <img src="docs/images/v2-place-angle.png" width="360" alt="Axol right arm placing a red cube into a green bin from another view"> |

| Bimanual table scene | Bimanual placement scene |
|---|---|
| <img src="docs/images/bimanual-wide.png" width="360" alt="Two Axol arms over red and blue table targets"> | <img src="docs/images/bimanual-place.png" width="360" alt="Two Axol arms placing objects into bins"> |

## Repository Layout

```text
AXOLRL/
  README.md

  after.py
  before.py
  axol_env.py
  bc_model.py
  collect_demos.py
  train_bc.py
  finetune_true.py
  rewards.py
  finetuned_points.zip
  imitation_policy.zip
  obs_stats_points.npz
  assets/

  rl/
    Compact research bundle for the imitation + PPO experiments.

  AxolRLFineTuner/
    Reusable wrapper layer around the v2 imitation-to-PPO workflow.

  bimanual/
    Two-arm PyBullet environment, scripted controller, PPO residual trainer,
    and a saved PPO checkpoint.

  axol/
    Local copy of the Almond Axol SDK repository.

  docs/images/
    README images.
```

## Install

Create an environment from the repo root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If PyBullet fails to build on macOS with a C++ header error, use the macOS SDK headers:

```bash
pip install setuptools wheel numpy
export SDKROOT="$(xcrun --show-sdk-path)"
export CXXFLAGS="-isysroot $SDKROOT -I$SDKROOT/usr/include/c++/v1"
pip install pybullet
```

## V2 Single-Arm Demo

Run the final v2 policy:

```bash
source .venv/bin/activate
python after.py
```

This opens a PyBullet GUI and runs the trained right-arm pick-and-place policy.
The robot picks up a red cube and places it into a green bin.

The minimal files needed for this v2 runtime are:

```text
after.py
axol_env.py
finetuned_points.zip
obs_stats_points.npz
assets/
requirements.txt
```

### What the v2 policy is

The v2 policy is an imitation-learning policy that was later improved with PPO.
It is not a manually scripted motion path.

At a high level, the pipeline is:

```text
scripted expert demonstrations
        -> behavior cloning / imitation policy
        -> PPO fine-tuning
        -> finetuned_points.zip
```

### Imitation learning in this repo

The imitation stage is behavior cloning.

Behavior cloning means:

1. The environment generates expert examples.
2. Each example contains an observation and the expert action for that observation.
3. A neural network is trained with supervised learning to copy those actions.
4. At test time, the network receives a new observation and predicts the action directly.

In this repo, the expert is a scripted PyBullet controller. In the real Axol SDK,
the expert would usually be a human teleoperator collecting demonstrations.
The learning idea is the same: copy expert behavior from recorded examples.

The important files are:

| File | Purpose |
|---|---|
| `collect_demos.py` | Collects expert observations/actions into `demos.npz`. |
| `train_bc.py` | Trains the behavior-cloning model from `demos.npz`. |
| `bc_model.py` | Defines the imitation policy network. |
| `imitation_policy.zip` | Saved imitation-only policy used by `before.py`. |
| `before.py` | Runs the imitation-only baseline on held-out positions. |

The imitation policy learns the skill from a limited set of demonstrated cube/bin
positions. That is intentionally narrow: the point is to create a realistic
imitation-learning limitation. A behavior-cloned policy can look good near the
training examples but become unreliable when the cube or bin is placed in a new
part of the table.

That is why `before.py` and `after.py` use the same held-out seeds. `before.py`
shows the imitation-only policy. `after.py` shows the policy after the RL stage.

### PPO fine-tuning for v2

After behavior cloning, the same policy is fine-tuned with PPO.

PPO stands for Proximal Policy Optimization. It is a reinforcement-learning
algorithm that updates a policy using rewards while keeping each update small
enough to avoid completely destroying the current behavior.

For this task, the reward comes from the pick-and-place goal:

- get near the cube
- grasp the cube
- carry it toward the bin
- release it inside the bin
- avoid bad motion and collisions

The trainer is `finetune_true.py`. It warm-starts from the imitation behavior,
then continues training in simulation. The output policy used by the v2 demo is:

```text
finetuned_points.zip
```

The observation normalization used with that policy is:

```text
obs_stats_points.npz
```

That normalization file matters. The policy was trained on normalized
observations, so the GUI demo needs the same stats at runtime.

## Bimanual Demo

Run the two-arm GUI:

```bash
cd bimanual
source ../.venv/bin/activate
python run_demo.py --bimanual --episodes 5 --slow 0.08
```

This opens a PyBullet scene with both Axol arms over a longer table.
The right arm handles the red object/bin side and the left arm handles the blue
object/bin side.

### What is scripted vs PPO in `bimanual/`

The default bimanual command above runs the scripted two-arm suction controller.
It does not load a policy unless `--policy` is provided.

The folder also includes residual PPO support:

```bash
cd bimanual
source ../.venv/bin/activate
python run_demo.py --policy ppo_axol.zip
```

For bimanual mode with a policy:

```bash
python run_demo.py --bimanual --policy ppo_axol.zip --episodes 5 --slow 0.08
```

The PPO setup in `bimanual/` is residual PPO. The environment first computes a
safe IK/scripted-prior joint target, then PPO predicts a small correction:

```text
final_joint_target = IK_prior + clamp(policy_action) * RESIDUAL_CLAMP
```

This is different from the root v2 policy. In the root v2 demo, the policy is
the main controller. In the bimanual PPO setup, PPO is a small residual on top of
an already-working controller.

The reason for residual PPO is safety and stability. Random PPO actions should
not be able to throw the arm through the table. The action is clamped to a small
joint-space adjustment, and the environment still applies collision checks and
rollback guards.

Important bimanual files:

| File | Purpose |
|---|---|
| `bimanual/axol_env.py` | Two-arm environment, suction model, guards, reward, and residual action handling. |
| `bimanual/run_demo.py` | GUI runner for scripted or PPO-residual demos. |
| `bimanual/train_ppo.py` | PPO trainer using Stable-Baselines3. |
| `bimanual/ppo_axol.zip` | Saved PPO residual checkpoint. |
| `bimanual/smoke_test.py` | Headless checks for the environment. |

## The `rl/` Bundle

The `rl/` folder is a compact bundle of the research files used while testing
the imitation-to-RL path.

It includes:

```text
rl/demo_rl_before_after.py
rl/demo_rl_after_only.py
rl/demo_after_only.py
rl/finetune_true.py
rl/rewards.py
rl/bc_model.py
rl/data/
rl/policies/
rl/assets/
```

Notes on the checkpoints in `rl/policies/`:

| Checkpoint | Meaning |
|---|---|
| `imitation_rl_demo.zip` | Imitation baseline for the RL comparison. |
| `finetuned_rl_demo.zip` | PPO-only fine-tuned checkpoint. |
| `finetuned_rl_demo_v2.zip` | Additional PPO checkpoint copy. |
| `finetuned_demo.zip` | Cleaner visual checkpoint that used extra expert-refresh examples; useful for demos, but not pure PPO-only RL. |

The root v2 demo uses `finetuned_points.zip`, not the `rl/policies/` files.

## The `AxolRLFineTuner/` Wrapper

`AxolRLFineTuner/` is the start of a cleaner reusable API around the v2
imitation-to-RL setup.

It does not replace the working scripts yet. Instead, it wraps them so the repo
has a clear path toward an SDK-style module.

```python
from AxolRLFineTuner import AxolRLFineTuner

tuner = AxolRLFineTuner()
result = tuner.evaluate()
tuner.run_gui_demo()
tuner.fine_tune()
```

The folder contains:

| File | Purpose |
|---|---|
| `config.py` | Runtime and training dataclasses. |
| `fine_tuner.py` | Main `AxolRLFineTuner` class. |
| `env_wrappers.py` | Environment constructors for v2-style training/eval. |
| `evaluators.py` | Held-out seed evaluation helpers. |
| `checkpoints.py` | PPO checkpoint load/save helpers. |
| `demos.py` | Small CLI for evaluate/gui/train commands. |

Example:

```bash
python -m AxolRLFineTuner.demos evaluate
python -m AxolRLFineTuner.demos gui
```

## Algorithm Summary

### Root v2

```text
Demonstrations:
  scripted expert generates observation/action pairs

Imitation:
  behavior cloning trains a neural policy to copy those actions

RL:
  PPO starts from the imitation behavior and trains against task reward

Runtime:
  after.py loads finetuned_points.zip and obs_stats_points.npz
```

### Bimanual

```text
Base controller:
  scripted IK + suction state machine

PPO:
  residual policy predicts small corrections around the scripted target

Runtime:
  run_demo.py --bimanual runs scripted bimanual control
  run_demo.py --policy ppo_axol.zip runs PPO residual control
```

## Notes

- This is a simulation repo, not real-robot deployment code.
- The robot model and meshes come from the Almond Axol project.
- The root v2 demo focuses on imitation learning followed by RL fine-tuning.
- The bimanual folder focuses on two-arm PyBullet control and residual PPO.
- The README images are stored in `docs/images/` so they render on GitHub.

## Attribution

The Axol SDK copy in `axol/` and the robot assets are from
[almond-bot/axol](https://github.com/almond-bot/axol). The PyBullet imitation,
PPO, and demo packaging in this repository were organized for these experiments.
