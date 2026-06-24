# Axol RL: imitation learning that learns to adapt

This repo is a proof-of-concept for one simple idea:

> Axol can learn a robot skill from demonstrations, but imitation alone usually only works well near the places it was shown. I added a reinforcement-learning fine-tuning step so the same policy can practice in simulation and work at new positions without collecting a new human demo for every case.

In plain words: **demos teach the robot what to do. RL teaches it how to keep doing it when the world moves around.**

The prototype uses the real Almond Axol robot model in PyBullet. The robot picks up a block and places it into a bin. The point is not just that the robot can do pick-and-place. The point is that the policy starts from imitation and then improves through RL so it can handle positions outside the original demonstrations.

## What It Shows

| V2 RL pick-and-place | Same policy, held-out placement |
|---|---|
| <img src="docs/images/v2-place-front.png" width="360" alt="Axol right arm placing the red cube into the green bin"> | <img src="docs/images/v2-place-angle.png" width="360" alt="Axol right arm placing the red cube into the green bin from another angle"> |

The main demo is the **v2 RL policy**:

- The robot uses a trained policy, not a hand-coded motion path.
- The cube and target are placed in held-out spots.
- The policy was first shaped by imitation, then improved with RL.
- The final result is smoother and more reliable than imitation alone.

There is also a bimanual demo showing both Axol arms coordinating on the table:

| Bimanual setup | Both arms placing blocks |
|---|---|
| <img src="docs/images/bimanual-wide.png" width="360" alt="Two Axol arms over a table with red and blue bins"> | <img src="docs/images/bimanual-place.png" width="360" alt="Two Axol arms placing blocks into bins"> |

The bimanual demo is currently a scripted controller. It is useful for showing the robot model, workspace, and two-arm task setup. The main RL selling point is the single-arm v2 policy.

## The Pitch

The current Axol SDK is built around imitation learning:

```text
collect demonstrations -> train imitation policy -> run policy
```

That is a strong foundation, but it has a natural limit. A behavior-cloned policy usually works best near the exact situations it saw during demonstrations. If the cube, bin, angle, or workspace changes, the usual answer is: collect more demos.

That gets expensive fast.

This repo adds the missing middle step:

```text
collect demonstrations -> train imitation policy -> RL fine-tune -> run stronger policy
```

The demo is meant to show this clearly:

1. Imitation gives the robot the basic skill.
2. RL lets the robot practice many variations in simulation.
3. The final policy handles positions it was not directly shown.
4. This reduces the need to manually teleoperate every possible setup.

That is the core Shawn/Almond selling point:

> Axol should not only copy demonstrations. It should use demonstrations as the starting point, then improve itself through reinforcement learning.

## Results

For the right-arm pick-and-place task:

| Policy | What it means | Result |
|---|---|---|
| Imitation only | Learned from demos, no RL adaptation | Works near demos, struggles out-of-distribution |
| RL fine-tuned | Starts from imitation, then practices with reward | Handles held-out positions much better |
| V2 demo policy | Clean packaged policy used by `after.py` | Places successfully across the held-out GUI demo |

The important point is not a single number. The important point is the before/after behavior: **the same skill becomes more useful after RL fine-tuning because it is no longer limited to only the demonstrated spots.**

## Run The Main V2 GUI

From the repo root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python after.py
```

This runs the trained v2 pick-and-place policy:

- `after.py`
- `axol_env.py`
- `finetuned_points.zip`
- `obs_stats_points.npz`
- `assets/`

Those are the key runtime pieces for the v2 RL GUI.

## Run The Bimanual GUI

```bash
cd bimanual
source ../.venv/bin/activate
python run_demo.py --bimanual --episodes 5 --slow 0.08
```

This runs the two-arm table demo. Again, this one is scripted right now. It is included because it shows the broader Axol workspace and the direction for future bimanual RL work.

## Repo Layout

```text
AXOLRL/
  README.md
  after.py
  axol_env.py
  finetuned_points.zip
  obs_stats_points.npz
  assets/

  rl/
    Compact RL research bundle.
    Includes before/after RL demos, PPO fine-tuning code, policy checkpoints,
    observation stats, rewards, and the Axol assets needed to reproduce the RL path.

  bimanual/
    Two-arm PyBullet demo with the Axol model.
    Current version is scripted and useful as the base for future bimanual RL.

  axol/
    Local copy of the Almond Axol SDK repository.

  docs/images/
    README screenshots.
```

## What Is Honest About This

This is a prototype, not a finished production robot stack.

The demo uses:

- PyBullet simulation
- low-dimensional state observations
- a small neural policy
- a hand-written reward
- PPO fine-tuning

The production version for the real Axol SDK would need:

- fine-tuning on the actual LeRobot policy format
- vision observations, not just state
- sim-to-real work or careful real-world RL
- stronger evaluation across many randomized tasks
- eventually, bimanual RL instead of a scripted two-arm controller

But the prototype proves the important architectural point: **RL can be added after imitation learning to make an Axol policy adapt beyond the demonstrations.**

## Why This Matters

- **Less teleoperation:** humans do not need to demonstrate every possible cube/bin position.
- **Better generalization:** the policy learns to handle unseen placements.
- **Cleaner product story:** Axol policies can move from copying to practicing.
- **Fits the SDK:** RL fine-tuning can be an added stage after imitation training, not a replacement for the current pipeline.

The final message is simple:

> I found the missing capability in the imitation stack, built a working prototype on the Axol model, and showed how RL fine-tuning can turn a demo-trained policy into a more adaptive robot policy.

## Attribution

The robot model in `assets/` and the SDK copy in `axol/` come from [almond-bot/axol](https://github.com/almond-bot/axol) and are subject to that project's license. The RL prototype code and packaged demos in this repo were built for this proof-of-concept.
