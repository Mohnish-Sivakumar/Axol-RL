Wave 3 implementation guide — simultaneous bimanual pick-and-place (for Codex)
Prereq: Wave 1 + Wave 2 are done (single-arm suction pick-place into a bin; arm selection left/right; per-arm ready poses; residual PPO). Read WAVE2_GUIDE.md first — all its §3 gotchas still apply. This doc adds Wave 3 on top.

0. The goal
Two cubes: a RED cube (spawns on the RIGHT half of the table) and a BLUE cube (spawns on the LEFT half).
Two bins/targets: a RED bin (right half) and a BLUE bin (left half).
Both arms move SIMULTANEOUSLY: the right arm picks the red cube → red bin, and at the same time the left arm picks the blue cube → blue bin.
Each arm operates entirely within its own half (red box + red bin both reachable by the right arm; blue box + blue bin both reachable by the left arm). This is a hard design rule — it keeps the arms from meeting in the middle.
Why simultaneous is feasible here
The two arms are independent kinematic chains (separate branches off the torso) — moving both at once does not couple their IK or dynamics. Wave 3 is essentially running two copies of the working single-arm controller in the same sim step, one per arm. The only new hazard is arm-vs-arm collision, handled by one extra guard (§3).

1. Key change vs Wave 2: nothing gets frozen
In Wave 2 you froze the non-active arm. In Wave 3 both arms are active — there is no frozen arm. So:

Drop the "freeze the other arm" logic for this mode (or gate it behind a bimanual flag so Wave 2's single-arm mode still works).
Keep the frozen-joint machinery ONLY for the truly-static joints (shoulder column / grippers / anything that was never an arm DOF). Both arms' 14 joints are now driven.
Your safety check flips from "idle arm drift = 0" to "both arms tracked, no arm-arm penetration, no table penetration".
2. Structure: two independent controller instances
The cleanest design is to make the per-arm controller state a small object/dict and keep one per arm. Each arm carries its own:

phase (RAISE/APPROACH/DESCEND/LIFT/CARRY/DROP/DONE)
eased_target (rate-limited Cartesian target)
grasped flag + grasp_rel (its suction weld to ITS cube)
its cube id, its bin center, its ready pose, its LOCAL_APPROACH, limits, etc.
Then in step():

For EACH arm: compute its scripted prior (_advance_eased_target using that arm's state) + its residual → its 7 candidate joint targets.
Save both arms' previous joint positions.
Drive BOTH arms' joints, step the sim substeps. Update both welded cubes every substep (each arm's _follow_grasped_cube for its own cube).
Run the guards (§3). If a violation, roll BOTH arms back to the saved safe state (simplest and safe), apply penalty.
Advance each arm's grasp/release independently.
reset():

Sample the red cube on the right half, blue cube on the left half; red bin on the right, blue bin on the left — all within the respective arm's reach, and non-overlapping. Validate reachability of each (cube, bin) pair by its arm; resample if not.
Snap each arm to its ready pose. Place both cubes + both bins.
Each arm starts at APPROACH.
Success = both cubes settled in their correct bins (hold for SUCCESS_HOLD_STEPS). Episode runs until both done or timeout. The arms will generally finish at slightly different times — that's fine; an arm in DONE just holds its ready/up pose while the other finishes.

3. NEW: arm-vs-arm self-collision guard
This is the only genuinely new mechanism. Today the table guard checks right-arm-links vs table. Add a check between the two arms:

getClosestPoints(robot, robot, linkIndexA=right_link, linkIndexB=left_link) for each pair of (right-arm link, left-arm link); flag a violation if the closest distance < a small negative penetration tolerance (reuse GUARD_PENETRATION_TOL).
On violation, roll BOTH arms back to the previous safe joint state (same rollback you already use for the table), apply a penalty.
Because each arm stays in its own half, this should rarely fire. To make it even safer by design, add a soft midline rule: clamp the right arm's hand target to x ≤ +ε and the left arm's to x ≥ −ε (small overlap band ε ~ 0.03), so neither hand crosses into the other's half. With both the design rule and the guard, collisions are essentially eliminated.

Note: PyBullet self-collision between links of the SAME body may need URDF_USE_SELF_COLLISION at load OR you can rely purely on the analytic getClosestPoints(robot, robot, linkA, linkB) distance check (preferred — no URDF flag needed, and you avoid spurious adjacent-link contacts). Only check the 8×8 cross pairs of (right link, left link), never a link against itself or its neighbor.

4. Two cubes, two bins — bookkeeping
Build two cubes with distinct colors: red [0.85,0.15,0.15,1], blue [0.15,0.25,0.85,1]. Two bins: red-tinted and blue-tinted (or keep both green but place a colored marker — colored bins read better on video).
Each arm's suction must weld ITS OWN cube. Keep arm.cube_id and disable collision only between THAT arm's links and THAT cube. Don't cross-wire them.
Each arm's closed-loop placement (_hand_goal_for_cube) targets ITS bin.
Clamp each free (ungrasped) cube to the tabletop independently.
5. RL (likely little/no retraining needed)
Because the arms are independent, the single-arm residual policy from Wave 2 can be run on each arm simultaneously — each arm feeds its own observation to the policy and applies its own residual. The scripted backbone + guards handle the rare interaction. Try this first — it may need zero retraining.

If you want a single joint policy instead:

Action = 14-dim (7 per arm). Observation = both arms' states + both cubes + both bins. Reward = sum of each arm's progress + a bonus when BOTH are placed, minus penalties for table/arm-arm rejections.
Use the SAME stable hyperparams: LR 1.5e-4, ent_coef=0, SubprocVecEnv, best-checkpoint saving (see Wave 2 §3 gotchas #6/#7). The bigger action space trains slower but the residual is still small. Recommendation: ship the scripted simultaneous demo first (it's the money shot), then add RL residual as polish.
6. Validation / acceptance criteria
Across many randomized seeds:

Both cubes grasped and placed in their correct-colored bins.
Both arms move (track them) and neither arm penetrates the table.
No arm-vs-arm penetration ever (the new guard holds).
Red cube always handled by the right arm in the right half; blue by the left arm in the left half; arms never cross the midline.
GUI (python run_demo.py) shows both arms working at the same time, each in its half, clean bent ready poses, gripper-tip grasps, high carries, drops into the matching bin.
7. Suggested order of work
Add a bimanual mode flag; keep Wave 1/2 single-arm modes intact and passing.
Refactor the per-arm controller state into a small per-arm object (one per arm). Get ONE arm running through it (regression check vs Wave 2).
Run BOTH arms in step() simultaneously (no freezing). Two cubes, two bins.
Add the arm-vs-arm self-collision guard + the midline clamp.
Validate scripted bimanual on many seeds (both placed, no penetration, no arm-arm collision).
RL: first just run the Wave-2 per-arm policy on both arms; only train a joint policy if needed.
Update run_demo.py, smoke_test.py, README.
Difficulty estimate
Steps 2–3 (two controllers in parallel): easy — it's duplication, the arms are kinematically independent.
Step 4 (self-collision guard): the only genuinely new logic; moderate, ~1 function + the midline clamp.
Step 6 (RL): likely trivial if reusing the per-arm policy.
The arms being independent chains in separate halves is what makes "simultaneous" tractable. Respect the midline rule + the new guard and it'll be clean.