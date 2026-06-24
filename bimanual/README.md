# Axol suction pick-and-place (PyBullet RL)

A self-contained PyBullet demo of the **Almond Axol** robot. Wave 3 adds a
longer table and a simultaneous two-arm scene: the right arm moves the red cube
to the red bin while the left arm moves the blue cube to the blue bin. Each arm
stays in its own half, the table is a hard obstacle, and a cross-arm guard rolls
both arms back if they ever penetrate each other.

> PyBullet only. No Viser, no MuJoCo.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt        # see macOS note below if pybullet fails to build

# Watch Wave 3: both arms pick + place at the same time (no RL needed):
python run_demo.py --bimanual

# Wave 2 single-arm mode still works, including the trained residual PPO:
python train_ppo.py --timesteps 100000 --n-envs 6
python run_demo.py --policy ppo_axol.zip

# Headless self-checks for Wave 2 compatibility and Wave 3 bimanual:
python smoke_test.py
```

### macOS note (pybullet build)
PyBullet compiles from source. If the build fails with `'cmath' file not found`,
point the compiler at the SDK first:

```bash
pip install setuptools wheel numpy
export SDKROOT="$(xcrun --show-sdk-path)"
export CXXFLAGS="-isysroot $SDKROOT -I$SDKROOT/usr/include/c++/v1"
pip install pybullet
```

## What you see

In Wave 3, the red cube and red bin spawn in the right arm's half of the longer
table, while the blue cube and blue bin spawn in the left arm's half. Both arms
start from bent ready poses and run independent copies of the suction state
machine at the same time:

```
APPROACH → move the wrist over the cube (travel height)
DESCEND  → lower onto the cube → SUCTION ON (palm contacts the cube)
LIFT     → raise straight up
CARRY    → carry slowly over to above the bin opening (cube glued to the hand)
DROP     → release while elevated → the cube falls into the bin by gravity
DONE     → ease back up, cube left sitting in the bin
```

## How the requirements are met

**Wave 2 single-arm mode is preserved.** In the default non-bimanual env, one
selected arm moves and the idle arm remains frozen with `idle_arm_max_drift`
near `0.0`.

**Wave 3 bimanual mode moves both arms.** With `bimanual=True` or
`python run_demo.py --bimanual`, both 7-DOF arms are driven simultaneously. Only
the truly static joints are held fixed.

**Suction grasp (no fingers needed).** The Axol gripper is a fixed link with no
actuated fingers, so grasping is modeled as suction: when the palm reaches the
cube (real proximity/contact check), the cube is rigidly attached to the hand
("vacuum on") and rides with it; it detaches only once it is over the bin and
lowered to resting height ("vacuum off"), so it is **placed, never dropped**.

**The table is a real obstacle and the robot can never pass through it.** A
`mass=0` `GEOM_BOX` static body with matching visual, friction, and contact
stiffness/damping. After every action a **hard table guard** runs: it saves the
previous arm joints, applies the action, steps the sim, checks arm/table
collision with **two independent methods** (`getClosestPoints`
penetration **and** an analytic AABB/geometry check), and if either fires it
**restores the saved safe state** and applies a penalty.

**Arm-vs-arm guard.** Wave 3 also checks right-arm links against left-arm links
with `getClosestPoints`. If a cross-arm penetration is detected, both arms roll
back to their previous safe joint states.

**Smooth, non-aggressive motion.** The controller tracks a *rate-limited
Cartesian target* (`HAND_SPEED` per step) and the joints are velocity-capped
(`JOINT_MAX_VEL`), so the arm eases between waypoints instead of snapping.

**Collision-free reset.** Wave 3 reset snaps both arms to high bent ready poses,
places red/blue cubes and bins in separated table halves, checks table and
arm-arm guards, then starts both controllers from `APPROACH`.

**PPO is residual.** `final_joint_target = IK_prior + clamp(action) *
RESIDUAL_CLAMP` (`0.025 rad`). Random PPO actions cannot fly the arm or break
the table guard — they only fine-tune the smooth scripted motion. Training runs
several PyBullet sims in parallel (`SubprocVecEnv`).

**Camera + logging.** The GUI camera faces the table/front. Wave 3 logs print
red/blue cube and bin positions, per-arm phases, grasp state, cube→bin distance,
table-collision flag, arm-collision flag, and whether a rollback happened.

## Files

| File | Purpose |
|------|---------|
| `axol_env.py`   | Environment: frozen joints, table obstacle + hard guard, suction grasp, smooth motion, scripted prior + residual action. |
| `run_demo.py`   | PyBullet GUI demo (scripted, or with a trained PPO residual). |
| `train_ppo.py`  | Residual PPO training (Stable-Baselines3, parallel envs). |
| `smoke_test.py` | Headless correctness checks. |
| `assets/`       | `axol.urdf` + STL meshes (from the almond-bot/axol SDK). |

## Results (measured)

- **Wave 3 scripted bimanual controller:** 20/20 randomized seeds placed both
  cubes in the correct bins, with no table or arm-arm collision.
- **Smoke test:** Wave 2 compatibility plus Wave 3 bimanual checks pass.
- **Residual PPO:** trains in parallel and maintains/refines the scripted
  success rate; see `train.log` for the success-rate-vs-timesteps curve.
