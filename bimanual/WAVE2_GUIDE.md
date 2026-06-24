# Wave 2 implementation guide — dual-arm selection (handoff for Codex)

This is a complete spec + gotchas guide for adding **Wave 2** to the Axol
pick-and-place project in `/Users/mohnishsivakumar/AXOLRL`. Wave 1 (single right
arm, suction pick-and-place into a bin, residual PPO) is **done and working**
(scripted 50/50, left-arm drift 0, no table penetration). Read this whole doc
before touching code — most of it is hard-won lessons that will save you hours.

---

## 0. The goal of Wave 2

Right now only the **right** arm works; the left arm is frozen. Wave 2:

1. The cube can spawn **anywhere on the table** (full width, left or right side);
   the bin spawns on the opposite side.
2. The robot **chooses which arm** (left or right) to use, based on which arm
   can best reach the cube (whichever is nearer / on that side).
3. Once an arm is chosen, **the other arm stays completely frozen** (0.0 drift).
   Only ONE arm ever moves per episode. **No bimanual / simultaneous motion** —
   that is explicitly out of scope and keeps the safety story intact.
4. Retrain the residual PPO so it works for the chosen arm.

The user's exact words: *"if the red cube is more to the left then it switches to
its left arm; if more to the right it uses the right arm. Whatever is easiest.
But it CANNOT use both arms. Once it decides on an arm, the other must not move."*

---

## 1. Current state of the code (what you're starting from)

Files (all in the project root):

| File | What it is |
|------|------------|
| `axol_env.py`   | The environment `AxolPickPlaceEnv(gym.Env)`. ~600 lines. Everything is currently **hardcoded to the right arm**. |
| `run_demo.py`   | PyBullet GUI demo. `python run_demo.py [--policy ppo_axol.zip] [--slow 0.11]`. |
| `train_ppo.py`  | Residual PPO via Stable-Baselines3, `SubprocVecEnv`, best-checkpoint saving. |
| `smoke_test.py` | Headless correctness checks. |
| `assets/`       | `axol.urdf` + STL meshes. URDF mesh paths were rewritten from `package://assembly/meshes/` to `meshes/`. |
| `.venv/`        | Virtualenv with pybullet, gymnasium, stable-baselines3, torch. **Use it.** |

Run anything with: `source .venv/bin/activate` first.

### How the env works today (right arm only)

- **Robot**: fixed-base Axol from URDF. 18 joints; the 7 right-arm revolute
  joints (`right_s1_0 … right_w2_0`, URDF joint indices 10–16) are the only
  actuated DOF. Hand/end-effector link = `right_gripper` (link 17).
- **Frozen joints**: every movable joint that is NOT a right-arm joint
  (`frozen_joint_ids`) is hard-reset to 0 on `reset()` and re-asserted with
  `POSITION_CONTROL` **every step** (`_hold_frozen_joints`). This is what keeps
  the left arm dead-still. `info["left_arm_max_drift"]` is verified to stay 0.0.
- **Table**: static `GEOM_BOX` (mass 0), friction + contact stiffness/damping.
- **Hard table guard** (in `step`): save right-arm joints → apply action → step
  sim → if `_table_violation()` (two independent checks: `getClosestPoints`
  penetration **and** an analytic AABB check) → restore saved joints + penalty.
- **Bin**: open-top green box (4 walls + floor), static, repositioned each reset
  via `_move_bin`.
- **Suction grasp** (finger-less hand → modeled as vacuum):
  - `_attach_suction`: welds the cube at a **canonical fingertip pose** in the
    hand frame (`grasp_rel = (LOCAL_APPROACH * FINGERTIP_DIST, identity)`), and
    disables gripper↔cube collision. So the cube is ALWAYS at the tip and tilts
    with the gripper.
  - `_follow_grasped_cube`: each sim substep, `cube_pose = hand_pose × grasp_rel`
    (rigid weld). Called inside the substep loop so the cube tracks smoothly.
  - `_hand_goal_for_cube(cube_target)`: closed-loop — returns the hand position
    that puts the welded cube at `cube_target`, given the current wrist
    orientation. Used so placement works regardless of wrist tilt.
  - `_release_suction`: re-enables collision, `grasped=False`. Cube drops by
    gravity into the bin.
- **Scripted state machine** (`_phase_goal`): phases
  `RAISE, APPROACH, DESCEND, LIFT, CARRY, DROP, DONE`. Reset starts at
  `APPROACH` (the ready pose is already raised, so RAISE is currently unused).
  Motion is a **rate-limited Cartesian target** (`_advance_eased_target`, capped
  at `HAND_SPEED` per step) + low joint velocity (`JOINT_MAX_VEL`) → smooth.
- **Grasp orientation**: `_aim_for_phase` aims the gripper AT the cube during
  APPROACH/DESCEND only (partial tilt, `AIM_FRACTION=0.9`), and position-only IK
  during carry. `_aim_orientation` computes a target quaternion as a small DELTA
  from the current orientation (see gotcha #3).
- **Ready pose**: fixed bent+raised pose computed in `_load_world` via IK to
  `(cx, cy-0.04, top+0.38)` with a straight-down orientation + an elbow-bent rest
  bias. Arm snaps to it on every reset.
- **Reward**: `-dist(hand,cube)` pre-grasp, `1 - dist(cube,bin)` post-grasp,
  small action + joint-velocity penalties (smoothness), `-0.5` on table
  rejection, `+10` on success. Success = cube settled in the bin for
  `SUCCESS_HOLD_STEPS`.
- **PPO is residual**: `final_joint_target = IK_prior + clamp(action) *
  RESIDUAL_CLAMP` (`RESIDUAL_CLAMP=0.025`). Random actions can't fly the arm.

### Measured facts (right arm) — verify, don't blindly trust
- Right-arm reachable region at grasp height: roughly **x ∈ [-0.34, 0.10],
  y ∈ [0.18, 0.50]** (table top z = 0.40).
- Right gripper fingertip is **~15 cm below the wrist link origin**
  (`FINGERTIP_DIST=0.155`). The wrist origin sits near the TOP of the gripper.
- Right gripper local approach axis (fingertips direction, in link frame):
  `LOCAL_APPROACH = (0, 0.265, -0.964)`.
- Right **elbow** joint `right_e1_0` only bends to **negative** angles
  (limit [-2.618, 0]). The left elbow is mirrored.

---

## 2. The plan, step by step

### Step A — Parameterize the env by `active_arm` (mechanical refactor)
Make everything that is hardcoded "right" depend on `self.active_*`, chosen per
reset. Concretely:

1. At `_load_world`, build BOTH arms' lookups and store them:
   - `self.arm_joint_ids = {"right": [...], "left": [...]}`
   - `self.arm_hand_link = {"right": link_id, "left": link_id}` (`left_gripper`)
   - `self.arm_link_ids = {...}` (the 8 links per arm, like `RIGHT_ARM_LINK_NAMES`
     mirrored to `left_*`)
   - per-arm joint lower/upper limits.
2. Add a method `_set_active_arm(arm)` that sets `self.active_joint_ids`,
   `self.active_hand_link`, `self.active_arm_links`, `self.active_lower/upper`,
   and `self.frozen_joint_ids = [every movable joint not in active_joint_ids]`.
3. Replace all `self.right_*` / `self.hand_link_id` / `RIGHT_ARM_LINK_NAMES`
   usages in the helpers (`_get_right_q`, `_drive_right_q`, `_hand_pos`,
   `_ik_to`, the table checks, suction, `_left_arm_max_drift`, obs) with the
   `self.active_*` equivalents. Rename `_get_right_q`→`_get_active_q` etc.
4. `_left_arm_max_drift` → `_idle_arm_max_drift`: measure drift over the
   **non-active** arm's joints (the one that must stay frozen). This is your key
   safety check and must stay 0.0.

The action/obs spaces stay **7-dim** (the active arm's 7 joints). The env is
created once; `active_arm` just changes which 7 joints are live each reset.

### Step B — Measure the LEFT arm (don't assume the mirror)
Write a one-off probe (like the ones in git history / my session) to measure for
the **left** arm:
- `LOCAL_APPROACH_LEFT` (its fingertip direction in link frame — likely
  `(0, -0.265, -0.964)` but MEASURE it: put the arm in a grasp pose, take the
  gripper link orientation, transform world `-z` into the link frame).
- `FINGERTIP_DIST_LEFT` (likely also ~0.155).
- The left arm's reachable region (mirror of right: probably **x ∈ [-0.10, 0.34],
  y ∈ [0.18, 0.50]**). Sweep IK over a grid, keep points with err < 0.02.
- A left **ready pose** (mirror of the right one: bent elbow, gripper straight
  down, high). The left elbow joint is `left_e1_0`; its sign convention is
  mirrored, so the elbow-bend rest bias may need the opposite sign.

Store these per-arm: `self.local_approach = {"right": ..., "left": ...}`,
`self.ready_pose = {"right": ..., "left": ...}`, etc.

### Step C — Arm selection + full-table randomization
1. In `reset`, sample the cube anywhere across the **full table width** (e.g.
   x ∈ [-0.30, 0.30], y ∈ [0.23, 0.45]); sample the bin on the **opposite side**,
   far apart (reuse the opposite-sides sampling already in Wave 1, just widen the
   x range to cover both arms).
2. **Choose the arm**: pick whichever arm reaches the cube best. Simplest robust
   rule: if `cube_x < boundary` use **right**, else **left**, where `boundary`
   is where the two reachable regions overlap (≈ 0.0; tune it). A safer rule:
   compute IK reachability for each arm to the cube and pick the one with smaller
   IK error / that is in-region. **Make sure both the cube AND the bin are
   reachable by the chosen arm** — if the bin is on the far side the chosen arm
   can't reach, you must either constrain spawns so one arm can do both, OR (the
   intended demo) the cube and bin are both within the chosen arm's half. Keep it
   simple: cube on left half → left arm handles a left-half cube → bin should be
   placed within that arm's reach too. **Re-validate that the chosen arm can
   reach both the cube and the bin; resample if not.**
3. `_set_active_arm(chosen)`, freeze the other, snap the active arm to its ready
   pose, place cube + bin.

### Step D — Re-validate the scripted controller (no RL yet)
Run the scripted controller (`use_residual=False`, action=0) over many seeds for
BOTH arms. Targets: grasp %, place %, **idle-arm drift = 0.0**, **zero table
penetration**. Expect to tune per-arm ready poses and the selection boundary.
Get this to ≥90% on both arms before touching RL.

### Step E — Retrain PPO (arm-aware)
The policy acts on the **active arm's 7 joints**. Because the arms are mirror
images, a single policy sees mirrored dynamics. Two options:
- **(Recommended) Mirror the left arm into the right's frame** for obs+action:
  when the left arm is active, negate the x-components of positions in the obs
  and mirror the action mapping, so the policy always "sees" a right-arm task.
  One policy, clean.
- **(Simpler, maybe good enough)** Add a one-hot arm flag to the obs and let one
  policy learn both. Since PPO is only a tiny residual on a working scripted
  controller, this may just work. Try this first; if it's unstable, do the
  mirror.
Train with the SAME hyperparams that worked in Wave 1 (see §3). Validate both
arms after.

---

## 3. CRITICAL gotchas (these cost me many hours — do not relearn them)

1. **IK MUST pass joint limits/ranges/restPoses.** Naive
   `calculateInverseKinematics` ignores limits and returns out-of-range
   solutions that, once clipped, can't reach forward (the elbow only bends one
   way). Always pass `lowerLimits/upperLimits/jointRanges/restPoses`. See
   `_ik_to`.

2. **Seed IK with the CURRENT joint config for efficient motion.** `_ik_to`
   defaults `rest=None` → uses current joint positions as `restPoses`, so the arm
   takes the nearest solution (no contorted detours). Only at reset do we pass
   `rest=self._ik_rest` (zeros) / a bent bias for the canonical ready pose. If you
   bias toward zeros during motion, the arm flails. Keep this behavior per-arm.

3. **Orientation IK: only a PARTIAL delta from the CURRENT orientation. NEVER a
   fixed global "point down" quaternion.** A hard global down-quaternion is
   unreachable at the workspace edges and wrecks position accuracy (I measured
   up to 0.5 m error). `_aim_orientation` builds a small rotation delta
   (`AIM_FRACTION=0.9`) from the current wrist orientation toward the aim
   direction. Use orientation **only during approach/descend** (the grasp visual);
   use **position-only IK during carry** (orientation there kills reach). The
   welded cube doesn't need a controlled wrist during carry — closed-loop
   placement handles it.

4. **Suction = canonical-tip weld + closed-loop placement.** Do NOT record the
   cube's natural pose at the grasp instant (it varies with grasp timing → cube
   looks detached / floats near the wrist). Weld at a FIXED fingertip offset
   (`grasp_rel = (LOCAL_APPROACH * FINGERTIP_DIST, identity)`). For placement,
   steer the HAND via `_hand_goal_for_cube` so the welded cube lands over the
   bin regardless of wrist tilt. Update the cube pose **every sim substep**
   (inside the substep loop) or the carry looks laggy.

5. **Geometry is tightly coupled — change one height, re-check all.** The gripper
   is ~15 cm long. Constraints that interact: gripper length, the cube carry
   height (must clear the bin walls), the lift/travel height, the bin wall
   height, and the arm's reach (~0.4 m). E.g. too much hang + tall walls = the
   cube can't clear the wall during carry; too high a travel = far cubes become
   unreachable. The working right-arm numbers: `LIFT_Z_OFF=0.26`,
   `CARRY_CUBE_OFF=0.12`, `BIN_HEIGHT=0.045`, ready pose at `top+0.38` with a
   straight-down gripper. Re-derive equivalents for the left arm.

6. **PPO collapses if trained too long at LR 3e-4** (I watched 100%→44%). Use
   **LR 1.5e-4**, `ent_coef=0`, and a **best-checkpoint callback**: evaluate
   every ~8k steps, save the model only when eval improves, seed the floor at the
   baseline. The FINAL weights are NOT trustworthy — always keep the best. This
   is already implemented in `train_ppo.py` (`BestCheckpointCallback`). ~50k
   steps is plenty; the residual peaks early.

7. **Use `SubprocVecEnv`, NOT `DummyVecEnv`, for parallel training.** Each env
   needs its own PyBullet connection; `DummyVecEnv` runs them in one process and
   they'd share a connection and corrupt each other. `SubprocVecEnv` gives each
   env its own process/connection. (Single-process training is ~50-130 ms/step
   and far too slow; 6 parallel envs gets it to ~15 min for 50k.)

8. **The sim is deterministic.** Same seed → identical result. If two "identical"
   runs differ, it's because the CODE differed, not RNG. Don't chase phantom
   nondeterminism.

9. **`setAdditionalSearchPath` only keeps the LAST path.** Load `plane.urdf` by
   absolute path from `pybullet_data.getDataPath()`; keep the assets path set for
   the robot/meshes. See `_connect`/`_load_world`.

10. **macOS pybullet build** (if you recreate the venv): it compiles from source
    and fails with `'cmath' file not found` unless you set the SDK first:
    ```
    pip install setuptools wheel numpy
    export SDKROOT="$(xcrun --show-sdk-path)"
    export CXXFLAGS="-isysroot $SDKROOT -I$SDKROOT/usr/include/c++/v1"
    pip install pybullet
    ```

---

## 4. How to validate (acceptance criteria)

For BOTH arms, across many randomized seeds:
- Cube grasped and placed in the bin (target ≥90% scripted, higher with PPO).
- **Idle (non-active) arm max drift = 0.0 rad** every episode. If the unused arm
  moves at all, that's the #1 bug to fix.
- **Zero table penetration** (the guard must roll back any violating action).
- The chosen arm matches the cube's side (left cube → left arm, right cube →
  right arm).
- GUI (`python run_demo.py`) looks clean: bent raised ready pose, gripper comes
  down onto the cube at the tip, carries high over the bin, drops it in.

Quick headless harness (adapt the ones used throughout Wave 1):
```python
env = AxolPickPlaceEnv(render_mode="direct", use_residual=False, max_steps=500, log_every=0)
# loop seeds, step with np.zeros(7), track success/grasped/idle_drift/penetration/chosen_arm
```

---

## 5. Suggested order of work
1. Step A (parameterize) — keep it passing Wave-1 tests with `active_arm="right"`
   forced. This de-risks the refactor before adding the left arm.
2. Step B (measure left arm) — probe scripts, store per-arm constants/ready pose.
3. Step C (selection + full randomization).
4. Step D (validate scripted on both arms, tune).
5. Step E (retrain PPO, validate).
6. Update `run_demo.py`, `smoke_test.py`, README.

Good luck — the single-arm machinery is solid; Wave 2 is mostly a careful
generalization plus measuring the left arm. Respect the gotchas in §3 and you'll
avoid the thrash.
