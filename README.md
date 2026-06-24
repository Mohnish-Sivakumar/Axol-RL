# Axol RL fine-tuning — teaching an imitation policy to generalize

A self-contained PyBullet prototype on the **[Almond Axol](https://github.com/almond-bot/axol)**
robot that demonstrates a capability the Axol SDK doesn't have yet:
**reinforcement-learning fine-tuning of an imitation policy** so it works at
positions it was *never demonstrated*.

The right arm does suction pick-and-place — it picks up a red cube and drops it
into a green bin — and the whole point of the demo is the **before → after**:

| | Held-out locations (never demonstrated, n=60) | Demo spots across the table |
|---|---|---|
| **Imitation only** (behavior cloning) | **38%** placed | 0 / 5 |
| **After RL fine-tuning** | **73%** placed | **5 / 5** |

The imitation policy is shown the task at only a **handful of table positions**.
On its own it works near those spots and fumbles everywhere else. RL fine-tuning
on the full table then teaches it to **generalize to arbitrary locations** — which
is exactly what the held-out evaluation measures (success at positions that are
not any of the demonstrated points).

---

## How this relates to the Axol SDK

The [Axol SDK](https://github.com/almond-bot/axol) does **imitation learning**
today: you `collect-data` (teleoperate episodes into a LeRobot dataset), train a
policy on those demonstrations, and `run-policy` to deploy. It does **not** have
any reinforcement-learning / fine-tuning step.

This repo mirrors that imitation workflow and adds the missing piece:

```
   Axol SDK today:        demos ──▶ behavior cloning ──▶ deploy
   This prototype adds:   demos ──▶ behavior cloning ──▶ RL FINE-TUNE ──▶ deploy
                                                          └─ generalizes beyond the demos
```

- It uses the **Axol robot model** (the `axol.urdf` + meshes from
  [`almond-bot/axol`](https://github.com/almond-bot/axol)).
- The behavior-cloning stage is the same paradigm as the SDK's LeRobot imitation
  (learn to copy demonstrations); here the "expert" is a scripted controller in
  sim instead of human teleoperation, so the demos are reproducible.
- The **RL fine-tuning stage is the new capability** — a single coherent policy,
  warm-started from the imitation policy and improved with PPO against a reward,
  so it covers the whole workspace rather than just the demonstrated points.

> **Scope / honesty:** this is a *prototype of the idea*, deliberately simplified
> to make the point clearly. It uses low-dimensional **state** observations (not
> camera images), a small MLP policy (not an ACT/diffusion transformer), and runs
> in **simulation** with a hand-written reward. Bringing this to the real Axol
> would mean RL-fine-tuning the actual LeRobot policy (vision, action chunking,
> sim-to-real), which is heavier — but the principle is identical, and it's
> genuinely absent from the SDK today.

---

## The idea in one picture

1. **Imitation** sees the expert at a sparse set of cube/bin spots on both sides
   of the table (`CUBE_DEMO_POINTS` in `axol_env.py`).
2. The behavior-cloned policy works *near* those spots, drops the task *between*
   and *beyond* them.
3. **RL fine-tuning** explores the full table and fills in the gaps — using only
   a reward, no new demonstrations.
4. We test on **held-out locations** (continuous random positions that are not
   any demo point) to prove the policy actually generalized, rather than
   memorized the demos.

---

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt          # see the macOS note below if pybullet fails to build
```

The trained policies are included, so you can watch the before/after immediately:

```bash
# BEFORE: imitation only — fumbles at held-out locations it was never shown
python before.py

# AFTER: same policy after RL fine-tuning — places the cube at those same spots
python after.py
```

Both run the **same five held-out locations** (cube spanning the far-left to the
far-right of the table); `before.py` places 0/5, `after.py` places 5/5.

### Reproduce the pipeline from scratch

```bash
python collect_demos.py        # 1. record the scripted expert at the sparse demo points -> demos.npz
python train_bc.py             # 2. behavior-clone the demos               -> bc_policy.pt  (the "before")
python finetune_true.py \      # 3. RL fine-tune on the full table         -> finetuned_points.zip (the "after")
    --train-region demo_wide --edge-envs 2 --gate-metric balanced \
    --obs-stats-path obs_stats_points.npz
```

### macOS note (pybullet build)

If `pip install pybullet` fails with a `'cmath' file not found` error, point the
build at the macOS SDK headers first:

```bash
pip install setuptools wheel numpy
export SDKROOT="$(xcrun --show-sdk-path)"
export CXXFLAGS="-isysroot $SDKROOT -I$SDKROOT/usr/include/c++/v1"
pip install pybullet
```

---

## What's in here

| File | Role |
|---|---|
| `axol_env.py` | The PyBullet environment (Axol right arm, suction grasp, table guard, demo-point / full-table cube & bin sampling). |
| `bc_model.py` | The behavior-cloning policy network. |
| `collect_demos.py` | Step 1 — record the scripted expert at the sparse demo points. |
| `train_bc.py` | Step 2 — behavior-clone the demos into the imitation policy. |
| `rewards.py` | The task reward used by RL fine-tuning (swappable per task). |
| `finetune_true.py` | Step 3 — warm-start from the imitation policy and fine-tune with PPO. |
| `before.py` / `after.py` | The before/after GUI demo on held-out locations. |
| `scan_heldout.py`, `measure_quality.py` | Evaluation tools (held-out success vs. distance from demos; motion-quality metrics). |
| `assets/` | The Axol robot model (URDF + meshes). |

Key design choices worth knowing:

- **Only the 7 right-arm joints move.** The left arm and grippers are frozen and
  re-asserted every step; the table is a hard obstacle a guard rolls any
  penetrating motion back against.
- **Suction grasp** is modeled as a kinematic weld at the gripper fingertip (the
  bare hand has no fingers), with automatic grasp/release reflexes.
- **One coherent policy.** RL fine-tuning is *true* fine-tuning of the imitation
  policy (warm-started + improved), not a frozen base with a separate correction
  term — so the motion stays smooth and it genuinely adapts.
- **Best-checkpoint saving.** PPO can drift after it peaks, so training keeps the
  best-evaluated checkpoint rather than the final weights.

---

## Attribution

The robot model in `assets/` (`axol.urdf` and the STL meshes) is the **Almond
Axol** robot from [`almond-bot/axol`](https://github.com/almond-bot/axol) and is
subject to its original license. Everything else here is original work built for
this demonstration.
