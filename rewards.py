"""
The SWAPPABLE piece of the fine-tuning loop: one reward function per task.

A reward maps the environment's per-step info dict to a scalar "how well is it
doing the goal."  To teach a NEW task, you write a new function here and point
rl_finetune.py at it -- nothing else changes.  This is what makes the loop
reusable rather than a one-off.
"""
import numpy as np


def pick_and_place(info, action):
    """Reward for: pick the cube up and drop it in the bin.

    Carry is shaped as LIFT -> TRAVERSE HIGH -> DROP: the cube must be raised
    above bin-wall clearance before the carry-to-bin reward turns on, so the
    policy lifts the cube over the wall instead of dragging it through.  Extra
    smoothness is applied at the two precision moments (final approach onto the
    cube, and hovering over the bin) to kill jitter there.
    """
    over_bin = info.get("over_bin", False)
    if not info["grasped"]:
        tip_to_cube = info.get("tip_to_cube", info["hand_to_cube"])
        progress = info.get("tip_progress", 0.0)
        r = -2.5 * tip_to_cube             # get the suction tip to the cube (strong pull)
        r += 5.0 * float(np.clip(progress, -0.01, 0.01))
        # Smooth attractor that grows over the LAST few cm to contact, so the
        # policy is pulled all the way onto the cube instead of grabbing early.
        r += 0.6 * float(np.exp(-tip_to_cube / 0.05))
        if tip_to_cube < 0.075:
            r += 0.20                      # reward committing into grasp range
            if progress < 0.0005:
                r -= 0.10                  # stop hovering just short of contact
        if tip_to_cube < 0.055:
            r += 0.30                      # strong bonus for decisively reaching onto the cube
        near_no_grasp = info.get("near_no_grasp_steps", 0)
        if near_no_grasp > 8:
            r -= 0.04 * (near_no_grasp - 8)
        r -= 0.6 * info.get("posture_pen", 0.0)
        # Calm the final approach (where the jitter showed up).
        carry_smooth = 3.0 if tip_to_cube < 0.10 else 1.4
    else:
        cube_progress = info.get("cube_progress", 0.0)
        cube_h = info.get("cube_height", 0.0)        # cube height above the table top
        lift_prog = info.get("lift_progress", 0.0)   # how much it rose THIS step
        LIFT_TARGET, CLEARANCE = 0.15, 0.13
        # Continuous height factor (0 on the table -> 1 at clearance height).
        height_frac = min(cube_h / CLEARANCE, 1.0)
        # Reward being high, and reward lifting up right now.
        r = 2.0 * min(cube_h, LIFT_TARGET)
        r += 4.0 * float(np.clip(lift_prog, -0.004, 0.004))
        # Carry reward COUPLED to height: progress toward the bin only pays off
        # when the cube is high, so it must lift the cube up BEFORE/while it
        # traverses (fixes the drag-low-then-lift-late motion).  Continuous
        # coupling (not a hard gate) keeps the objective smooth so PPO stays stable.
        r += height_frac * (1.0 - info["cube_to_bin"])
        r += 4.0 * height_frac * float(np.clip(cube_progress, -0.01, 0.01))
        if over_bin and cube_h >= CLEARANCE:
            r += 0.30                      # commit to the drop once high over target
            if not info.get("release_ready", False) and cube_progress < 0.0005:
                r -= 0.10                  # stop wobbling above the bin
        # Efficiency: discourage a contorted arm + excess joint motion while
        # carrying (the bent-wrist flailing), so the carry is clean.
        r -= 0.6 * info.get("posture_pen", 0.0)
        r -= 0.05 * info.get("joint_speed", 0.0)
        carry_smooth = 3.5 if over_bin else 3.0      # smoother carry overall
    r -= carry_smooth * info.get("action_delta", 0.0)   # SMOOTHNESS: penalize jerky changes
    r -= 1.0 * info.get("target_accel", 0.0)   # stronger penalty on target direction flips
    r -= 0.03 * info.get("joint_speed", 0.0)
    r -= 0.01                              # mild time pressure
    if info["rejected"]:
        r -= 0.5                           # discourage table-violating actions
    if info["success"]:
        r += 10.0
    return r


# Registry so the trainer can pick a task by name.
REWARDS = {
    "pick_and_place": pick_and_place,
}
