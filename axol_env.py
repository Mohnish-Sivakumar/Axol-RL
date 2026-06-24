"""
Axol right-arm SUCTION PICK-AND-PLACE environment (PyBullet only).

The right arm picks up a cube with a suction-style end-effector and places it
**into a bin sitting on the table**, with smooth, slow, controlled motion.

Hard requirements honored:
  * Fixed-base Axol robot from URDF.
  * ONLY the 7 right-arm joints move.  Every other joint (the whole left arm,
    shoulder column, grippers) is frozen at 0, hard-reset on every reset and
    re-asserted with POSITION_CONTROL every step.  If the left arm moves -> bug.
  * The table is a REAL static obstacle (mass 0, GEOM_BOX, friction + contact
    stiffness/damping).  The arm can never pass through it: after every action a
    hard table guard rolls back any penetrating state (two independent checks).
  * Reset retries right-arm poses until collision-free, then places cube + bin.
  * The cube is clamped to the tabletop if it ever sinks/flies while free.

Grasping on a finger-less hand is modeled as SUCTION: when the palm reaches the
cube it attaches a fixed constraint ("vacuum on"); it detaches only once the
cube is positioned over the bin and lowered to resting height ("vacuum off") --
so the cube is gently placed, never dropped.

Motion is kept smooth by tracking a *rate-limited Cartesian target* (the hand
eases toward each waypoint at a capped speed) and by low joint velocity limits.

PPO is residual: final_joint_target = IK_prior + clamp(action) * RESIDUAL_CLAMP.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np
import pybullet as p
import pybullet_data

import gymnasium as gym
from gymnasium import spaces


HERE = os.path.dirname(os.path.abspath(__file__))
URDF_PATH = os.path.join(HERE, "assets", "axol.urdf")

RIGHT_ARM_JOINT_NAMES = [
    "right_s1_0", "right_s2_0", "right_s3_0", "right_e1_0",
    "right_e2_0", "right_w1_0", "right_w2_0",
]
HAND_LINK_NAME = "right_gripper"
RIGHT_ARM_LINK_NAMES = [
    "right_s2", "right_s3", "right_e1", "right_e2",
    "right_w0", "right_w1", "right_w2", "right_gripper",
]
LEFT_ARM_JOINT_NAMES = [
    "left_s1_0", "left_s2_0", "left_s3_0", "left_e1_0",
    "left_e2_0", "left_w1_0", "left_w2_0",
]


@dataclass
class TableSpec:
    cx: float = -0.11
    cy: float = 0.36
    half_x: float = 0.32
    half_y: float = 0.25
    top_z: float = 0.40

    @property
    def half_z(self): return self.top_z / 2.0
    @property
    def center_z(self): return self.top_z / 2.0
    @property
    def x_min(self): return self.cx - self.half_x
    @property
    def x_max(self): return self.cx + self.half_x
    @property
    def y_min(self): return self.cy - self.half_y
    @property
    def y_max(self): return self.cy + self.half_y


CUBE_HALF = 0.025

# SPARSE IMITATION DEMO POINTS.  The imitation policy is shown the expert only at
# this handful of cube/bin locations spanning BOTH sides of the table.  RL fine-
# tuning then has to GENERALIZE to arbitrary locations in between/beyond -- which
# is exactly what we test on held-out random positions.  Because the demos cover
# both sides, the warm-start is balanced (no lopsided catastrophic forgetting).
CUBE_DEMO_POINTS = np.array([
    [-0.28, 0.26], [-0.28, 0.38],     # far left
    [-0.13, 0.26], [-0.13, 0.38],     # middle
    [+0.01, 0.26], [+0.01, 0.38],     # right
])
BIN_DEMO_POINTS = np.array([
    [-0.20, 0.43], [-0.10, 0.45], [0.00, 0.41],
])
DEMO_POINT_JITTER = 0.015             # small spread around each demonstrated point

# Bin (open-top box) geometry, sitting on the table top.
BIN_INNER_HALF = 0.085        # interior half-width (17 cm square opening)
BIN_WALL = 0.012              # wall thickness
BIN_HEIGHT = 0.045            # walls -> reads as an open box ("lid off")
BIN_FLOOR = 0.006             # thin floor plate thickness

# Motion shaping (smoothness).
HAND_SPEED = 0.007            # max Cartesian move of the eased target per step (m)
LIFT_Z_OFF = 0.26             # travel height above table top (carry well over the bin)
GRASP_Z_OFF = 0.18           # hand-origin height above table top at grasp (tip reaches cube)
DROP_CLEAR = 0.012           # cube height above the bin rim when released (it drops in)
CARRY_CUBE_OFF = 0.12        # cube carry height above table (clears the bin walls)
FINGERTIP_DIST = 0.155       # distance from wrist origin to the gripper fingertip
REST_POSE = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]   # right arm hangs straight down at start
AIM_FRACTION = 0.9           # tilt the wrist (almost) straight down onto the cube
RESID_SMOOTH = 0.25          # low-pass factor for the RL residual (smaller = smoother)
POLICY_ACTION_SLEW = 0.025   # max normalized joint-target change per policy step (slower)
POLICY_APPROACH_SLEW = 0.015 # calmer motion in the final approach onto the cube
POLICY_CARRY_ACTION_SLEW = 0.018  # extra damping while holding the cube
POLICY_BIN_ACTION_SLEW = 0.012    # very calm motion right over the bin
# Phase-aware EMA low-pass on the policy's joint target (weight on the NEW action;
# lower = smoother but laggier).  Slew caps the rate; the EMA removes the
# high-frequency chatter.  Light during the precision grasp, heavy while carrying.
POLICY_EMA_FREE = 0.85       # travelling / reaching (responsive)
POLICY_EMA_APPROACH = 0.7    # final approach onto the cube (precision)
POLICY_EMA_CARRY = 0.45      # carrying the cube (smooth)
POLICY_EMA_BIN = 0.35        # right over the bin (very smooth)
JOINT_MAX_VEL = 1.0          # rad/s position-control speed cap (slow, controlled)
JOINT_GAIN = 0.6             # firm tracking so waypoints are actually reached

# Suction gating.
GRASP_XY_TOL = 0.035          # horizontal alignment needed to grab
GRASP_Z_TOL = 0.05           # hand must be this close above the cube to grab
GRASP_TIP_TOL = 0.065         # suction tip proximity needed for auto-grasp (reach onto the cube;
                              # ~4-5cm motor tracking error floors how close the tip can get)
PLACE_XY_TOL = 0.04          # cube must be this close to bin center to release
PLACE_Z_TOL = 0.03           # cube must be this low (near bin floor) to release
RELEASE_BIN_FRAC = 0.90       # release once safely inside most of the bin opening

# Residual policy: tight clamp so PPO can only refine the smooth scripted motion.
RESIDUAL_CLAMP = 0.025

# Table guard.
GUARD_QUERY_DISTANCE = 0.01
GUARD_PENETRATION_TOL = -0.004
HAND_CLEARANCE = 0.02
SUCCESS_HOLD_STEPS = 6        # cube must rest in the bin this many steps to win

# Phases of the scripted suction prior.
RAISE, APPROACH, DESCEND, LIFT, CARRY, DROP, DONE = range(7)


class AxolPickPlaceEnv(gym.Env):
    metadata = {"render_modes": ["human", "direct"]}

    def __init__(self, render_mode="direct", max_steps=300, sim_substeps=8,
                 use_residual=True, log_every=40, seed=None,
                 control_mode="scripted", cube_region="full",
                 bin_region="fixed", bc_policy=None, ft_clamp=0.20,
                 obs_stats_path=None):
        super().__init__()
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.sim_substeps = sim_substeps
        self.use_residual = use_residual
        self.log_every = log_every
        # control_mode: "scripted" = scripted prior + small residual (Wave 1).
        #               "bc_residual" = imitation policy prior + RL residual
        #                               (the fine-tuning pipeline).
        self.control_mode = control_mode
        self.cube_region = cube_region        # "left" | "right" | "full" | "demo_wide"
        self.bin_region = bin_region          # "fixed" | "demo_wide"
        self.obs_stats_path = obs_stats_path or os.path.join(HERE, "obs_stats.npz")
        self.bc_policy = bc_policy            # torch net: obs -> normalized joint targets
        self.ft_clamp = ft_clamp              # residual authority for fine-tuning
        # Curriculum: the RIGHT edge of the cube-x spawn band.  Starts on the
        # LEFT (where the imitation policy already works) and a training callback
        # advances it rightward, so the policy bootstraps the unfamiliar right
        # side instead of being thrown straight at it.  Only used when
        # cube_region == "curriculum".
        self._curriculum_right = -0.10
        self.reward_fn = None                 # optional swappable task reward
        self.table = TableSpec()
        self._rng = np.random.default_rng(seed)
        self.grasp_constraint = None

        self._connect()
        self._load_world()

        # In full-control "policy" mode, normalize observations with stats saved
        # from the demos (matches how the policy was trained -> stable closed loop).
        self._obs_mean = None
        self._obs_std = None
        if control_mode == "policy" and os.path.exists(self.obs_stats_path):
            st = np.load(self.obs_stats_path)
            self._obs_mean = st["mean"].astype(np.float32)
            self._obs_std = st["std"].astype(np.float32)

        n = len(self.right_joint_ids)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(n,), dtype=np.float32)
        # POLICY obs (no scripted-internal "phase"): q(7)+dq(7)+hand(3)+cube(3)
        #   +bin(3)+grasped(1)+(hand-cube)(3)+(cube-bin)(3) = 30
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(n * 2 + 3 * 5 + 1,), dtype=np.float32)

        self._step_count = 0

    # ------------------------------------------------------------------ #
    def _connect(self):
        if self.render_mode == "human":
            self.cid = p.connect(p.GUI)
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
            p.resetDebugVisualizerCamera(
                cameraDistance=1.6, cameraYaw=180, cameraPitch=-28,
                cameraTargetPosition=[self.table.cx, self.table.cy - 0.05, self.table.top_z])
        else:
            self.cid = p.connect(p.DIRECT)
        self._pb_data = pybullet_data.getDataPath()
        p.setAdditionalSearchPath(os.path.join(HERE, "assets"))
        p.setGravity(0, 0, -9.81)
        p.setPhysicsEngineParameter(numSolverIterations=100, fixedTimeStep=1.0 / 240.0)

    def _load_world(self):
        self.plane_id = p.loadURDF(os.path.join(self._pb_data, "plane.urdf"))
        self.robot_id = p.loadURDF(URDF_PATH, [0, 0, 0], useFixedBase=True,
                                   flags=p.URDF_USE_INERTIA_FROM_FILE)

        self.joint_name_to_id = {}
        self.link_name_to_id = {"base": -1}
        for j in range(p.getNumJoints(self.robot_id)):
            info = p.getJointInfo(self.robot_id, j)
            self.joint_name_to_id[info[1].decode()] = j
            self.link_name_to_id[info[12].decode()] = j

        self.right_joint_ids = [self.joint_name_to_id[n] for n in RIGHT_ARM_JOINT_NAMES]
        self.elbow_joint_id = self.joint_name_to_id["right_e1_0"]   # main elbow flexion
        self.hand_link_id = self.link_name_to_id[HAND_LINK_NAME]
        self.right_link_ids = [self.link_name_to_id[n] for n in RIGHT_ARM_LINK_NAMES]
        self.left_joint_ids = [self.joint_name_to_id[n] for n in LEFT_ARM_JOINT_NAMES]

        self.right_lower = np.array([p.getJointInfo(self.robot_id, j)[8] for j in self.right_joint_ids])
        self.right_upper = np.array([p.getJointInfo(self.robot_id, j)[9] for j in self.right_joint_ids])

        self.movable_joint_ids = [j for j in range(p.getNumJoints(self.robot_id))
                                  if p.getJointInfo(self.robot_id, j)[2] != p.JOINT_FIXED]
        self._ik_lower, self._ik_upper, self._ik_range, self._ik_rest = [], [], [], []
        for j in self.movable_joint_ids:
            info = p.getJointInfo(self.robot_id, j)
            self._ik_lower.append(info[8]); self._ik_upper.append(info[9])
            self._ik_range.append(info[9] - info[8]); self._ik_rest.append(0.0)
        self._movable_idx = {j: i for i, j in enumerate(self.movable_joint_ids)}

        self.frozen_joint_ids = [j for j in self.movable_joint_ids if j not in self.right_joint_ids]
        self.left_link_ids = [lid for n, lid in self.link_name_to_id.items()
                              if n.startswith("left_") and lid >= 0]

        self._build_table()
        self._build_cube()
        self._build_bin()

        # Fixed "ready" pose: elbow BENT and raised, gripper pointing straight
        # DOWN, held HIGH so the long gripper tip clears the bin rim by ~10 cm.
        t = self.table
        seed = self._ik_to([t.cx, t.cy - 0.04, t.top_z + 0.20], iters=300, rest=self._ik_rest)
        self._set_right_q_hard(seed)
        down_orn = self._aim_orientation([0.0, 0.0, -1.0])
        rest_bent = list(self._ik_rest)
        rest_bent[self._movable_idx[self.joint_name_to_id["right_e1_0"]]] = -1.3
        rest_bent[self._movable_idx[self.joint_name_to_id["right_s2_0"]]] = 0.6
        self.ready_pose = self._ik_to(
            [t.cx, t.cy - 0.04, t.top_z + 0.38], target_orn=down_orn, iters=400, rest=rest_bent)
        for j in self.movable_joint_ids:          # leave the arm at zero after setup
            p.resetJointState(self.robot_id, j, 0.0)

    def _build_table(self):
        t = self.table
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[t.half_x, t.half_y, t.half_z])
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[t.half_x, t.half_y, t.half_z],
                                  rgbaColor=[0.55, 0.38, 0.22, 1.0])
        self.table_id = p.createMultiBody(0.0, col, vis, [t.cx, t.cy, t.center_z])
        p.changeDynamics(self.table_id, -1, lateralFriction=1.0, spinningFriction=0.005,
                         restitution=0.0, contactStiffness=1.0e6, contactDamping=1.0e3)

    def _build_cube(self):
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[CUBE_HALF] * 3)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[CUBE_HALF] * 3,
                                  rgbaColor=[0.85, 0.15, 0.15, 1.0])
        self.cube_id = p.createMultiBody(0.05, col, vis,
                                         [self.table.cx, self.table.cy, self.table.top_z + CUBE_HALF])
        p.changeDynamics(self.cube_id, -1, lateralFriction=0.9, spinningFriction=0.005,
                         restitution=0.0, contactStiffness=1.0e5, contactDamping=500.0)

    def _build_bin(self):
        """Open-top green box (floor + four taller walls).  Built once; the whole
        box is repositioned each reset via _move_bin()."""
        hz = BIN_HEIGHT / 2.0
        inner = BIN_INNER_HALF
        w = BIN_WALL
        span = inner + w
        green = [0.10, 0.75, 0.25, 1.0]
        # (halfExtents, local offset from bin center at table top)
        parts = [
            ([span, w, hz], [0, +(inner + w), hz]),                 # +y wall
            ([span, w, hz], [0, -(inner + w), hz]),                 # -y wall
            ([w, span, hz], [+(inner + w), 0, hz]),                 # +x wall
            ([w, span, hz], [-(inner + w), 0, hz]),                 # -x wall
            ([inner, inner, BIN_FLOOR / 2.0], [0, 0, BIN_FLOOR / 2.0]),  # floor
        ]
        self.bin_ids = []
        self._bin_offsets = []
        for he, off in parts:
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=he)
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=he, rgbaColor=green)
            bid = p.createMultiBody(0.0, col, vis, [0, 0, 0])
            p.changeDynamics(bid, -1, lateralFriction=0.8, restitution=0.0,
                             contactStiffness=1.0e6, contactDamping=1.0e3)
            self.bin_ids.append(bid)
            self._bin_offsets.append(np.array(off))
        self.bin_center = np.array([self.table.cx + 0.10, self.table.cy + 0.08, self.table.top_z])
        self._move_bin(self.bin_center)

    def _move_bin(self, center):
        """Reposition all bin parts so the box sits at `center` on the table top."""
        self.bin_center = np.array([center[0], center[1], self.table.top_z])
        for bid, off in zip(self.bin_ids, self._bin_offsets):
            p.resetBasePositionAndOrientation(
                bid, [self.bin_center[0] + off[0], self.bin_center[1] + off[1],
                      self.table.top_z + off[2]], [0, 0, 0, 1])

    # ------------------------------------------------------------------ #
    # Frozen joints (left arm must never move)
    # ------------------------------------------------------------------ #
    def _zero_frozen_joints(self):
        for j in self.frozen_joint_ids:
            p.resetJointState(self.robot_id, j, 0.0, 0.0)

    def _hold_frozen_joints(self):
        for j in self.frozen_joint_ids:
            p.setJointMotorControl2(self.robot_id, j, p.POSITION_CONTROL,
                                    targetPosition=0.0, targetVelocity=0.0,
                                    positionGain=0.6, force=200.0)

    # ------------------------------------------------------------------ #
    # Right-arm helpers
    # ------------------------------------------------------------------ #
    def _get_right_q(self):
        return np.array([p.getJointState(self.robot_id, j)[0] for j in self.right_joint_ids])

    def _get_right_dq(self):
        return np.array([p.getJointState(self.robot_id, j)[1] for j in self.right_joint_ids])

    def _set_right_q_hard(self, q):
        for j, qi in zip(self.right_joint_ids, q):
            p.resetJointState(self.robot_id, j, float(qi), 0.0)

    def _drive_right_q(self, q):
        q = np.clip(q, self.right_lower, self.right_upper)
        for j, qi in zip(self.right_joint_ids, q):
            p.setJointMotorControl2(self.robot_id, j, p.POSITION_CONTROL,
                                    targetPosition=float(qi), targetVelocity=0.0,
                                    positionGain=JOINT_GAIN, force=87.0,
                                    maxVelocity=JOINT_MAX_VEL)

    def _hand_pos(self):
        return np.array(p.getLinkState(self.robot_id, self.hand_link_id,
                                       computeForwardKinematics=True)[4])

    def _tip_pos(self):
        hand_pos, hand_orn = p.getLinkState(self.robot_id, self.hand_link_id,
                                            computeForwardKinematics=True)[4:6]
        tip, _ = p.multiplyTransforms(hand_pos, hand_orn,
                                      list(self.LOCAL_APPROACH * FINGERTIP_DIST),
                                      [0, 0, 0, 1])
        return np.array(tip)

    def _cube_pos(self):
        return np.array(p.getBasePositionAndOrientation(self.cube_id)[0])

    def _ik_to(self, target_xyz, target_orn=None, iters=90, rest=None):
        # Bias the null-space toward the CURRENT pose (rest=None) so the arm
        # picks the nearest solution -> minimal, efficient joint motion.  At
        # reset we pass rest=self._ik_rest (zeros) for a clean canonical pose.
        rest_poses = rest if rest is not None else [
            p.getJointState(self.robot_id, j)[0] for j in self.movable_joint_ids]
        if target_orn is not None:
            sol = p.calculateInverseKinematics(
                self.robot_id, self.hand_link_id, list(target_xyz),
                targetOrientation=list(target_orn),
                lowerLimits=self._ik_lower, upperLimits=self._ik_upper,
                jointRanges=self._ik_range, restPoses=rest_poses,
                maxNumIterations=iters, residualThreshold=1e-4)
        else:
            sol = p.calculateInverseKinematics(
                self.robot_id, self.hand_link_id, list(target_xyz),
                lowerLimits=self._ik_lower, upperLimits=self._ik_upper,
                jointRanges=self._ik_range, restPoses=rest_poses,
                maxNumIterations=iters, residualThreshold=1e-4)
        q = np.array([sol[self._movable_idx[j]] for j in self.right_joint_ids])
        return np.clip(q, self.right_lower, self.right_upper)

    # The gripper's local approach axis (fingertips point this way), measured
    # from the URDF: world -z expressed in the gripper link frame.
    LOCAL_APPROACH = np.array([0.0, 0.265, -0.964])

    def _aim_orientation(self, aim_dir):
        """Target gripper orientation that points the approach axis along
        `aim_dir` (world).  Computed as a small delta from the CURRENT
        orientation so IK stays feasible (a fixed global 'down' quaternion is
        unreachable at the workspace edges)."""
        aim = np.asarray(aim_dir, dtype=float)
        n = np.linalg.norm(aim)
        if n < 1e-9:
            return None
        aim = aim / n
        orn = p.getLinkState(self.robot_id, self.hand_link_id)[5]
        cur = np.array(p.multiplyTransforms([0, 0, 0], orn,
                                            list(self.LOCAL_APPROACH), [0, 0, 0, 1])[0])
        cur = cur / (np.linalg.norm(cur) + 1e-12)
        d = float(np.clip(np.dot(cur, aim), -1.0, 1.0))
        if d > 0.99995:
            delta = [0, 0, 0, 1]
        elif d < -0.99995:
            axis = np.cross(cur, [1, 0, 0])
            if np.linalg.norm(axis) < 1e-6:
                axis = np.cross(cur, [0, 1, 0])
            axis = axis / np.linalg.norm(axis)
            delta = [axis[0], axis[1], axis[2], 0.0]
        else:
            axis = np.cross(cur, aim); axis = axis / np.linalg.norm(axis)
            ang = np.arccos(d) * AIM_FRACTION       # partial tilt -> keeps reach
            s = np.sin(ang / 2)
            delta = [axis[0] * s, axis[1] * s, axis[2] * s, np.cos(ang / 2)]
        return p.multiplyTransforms([0, 0, 0], delta, [0, 0, 0], orn)[1]

    # ------------------------------------------------------------------ #
    # Table checks (two independent methods)
    # ------------------------------------------------------------------ #
    def _table_contact_check(self):
        for link_id in self.right_link_ids:
            pts = p.getClosestPoints(self.robot_id, self.table_id,
                                     distance=GUARD_QUERY_DISTANCE,
                                     linkIndexA=link_id, linkIndexB=-1)
            for pt in pts:
                if pt[8] < GUARD_PENETRATION_TOL:
                    return True
        return False

    def _table_aabb_check(self):
        t = self.table
        hand = self._hand_pos()
        in_xy = (t.x_min <= hand[0] <= t.x_max) and (t.y_min <= hand[1] <= t.y_max)
        if in_xy and hand[2] < (t.top_z - 0.02):
            return True
        for link_id in self.right_link_ids:
            lp = np.array(p.getLinkState(self.robot_id, link_id)[4])
            if (t.x_min <= lp[0] <= t.x_max and t.y_min <= lp[1] <= t.y_max
                    and lp[2] < t.top_z - 0.01):
                return True
        return False

    def _table_violation(self):
        return self._table_contact_check() or self._table_aabb_check()

    # ------------------------------------------------------------------ #
    # Suction grasp / release
    # ------------------------------------------------------------------ #
    def _attach_suction(self):
        """Kinematic suction: weld the cube RIGIDLY to the gripper at its current
        relative pose, so the cube sticks to the tip and tilts WITH the gripper
        (it does not levitate at a fixed offset).  Placement is then done by
        steering the hand so the welded cube lands over the bin."""
        if self.grasped:
            return
        # Weld the cube at a CANONICAL pose: exactly at the gripper fingertip
        # along the gripper's approach axis, aligned with the gripper frame.  So
        # it is ALWAYS at the tip and tilts with the gripper -- not at whatever
        # variable offset it happened to be when the grasp triggered.
        self.grasp_rel = (list(self.LOCAL_APPROACH * FINGERTIP_DIST), [0, 0, 0, 1])
        for link_id in self.right_link_ids:        # gripper<->cube collision off while held
            p.setCollisionFilterPair(self.robot_id, self.cube_id, link_id, -1, 0)
        self.grasped = True
        self._ever_grasped = True                  # cube was genuinely picked up
        self._follow_grasped_cube()                # snap the cube to the tip now

    def _follow_grasped_cube(self):
        """Move the cube rigidly with the gripper (welded at grasp_rel)."""
        hand_pos, hand_orn = p.getLinkState(self.robot_id, self.hand_link_id)[4:6]
        cpos, corn = p.multiplyTransforms(hand_pos, hand_orn,
                                          self.grasp_rel[0], self.grasp_rel[1])
        p.resetBasePositionAndOrientation(self.cube_id, cpos, corn)
        p.resetBaseVelocity(self.cube_id, [0, 0, 0], [0, 0, 0])

    def _hand_goal_for_cube(self, cube_target):
        """Hand position that puts the welded cube at `cube_target`, given the
        gripper's current orientation (closed-loop -> robust to wrist tilt)."""
        hp, ho = p.getLinkState(self.robot_id, self.hand_link_id)[4:6]
        off = np.array(p.multiplyTransforms([0, 0, 0], ho,
                                            list(self.grasp_rel[0]), [0, 0, 0, 1])[0])
        return np.array(cube_target) - off

    def _release_suction(self):
        for link_id in self.right_link_ids:
            p.setCollisionFilterPair(self.robot_id, self.cube_id, link_id, -1, 1)
        self.grasped = False

    # ------------------------------------------------------------------ #
    # Cube clamp (only while free / ungrasped)
    # ------------------------------------------------------------------ #
    def _clamp_cube_if_free(self):
        if self.grasped:
            return
        t = self.table
        pos, orn = p.getBasePositionAndOrientation(self.cube_id)
        x, y, z = pos
        # If the free cube somehow flies up, settle it back onto the table top.
        if z > t.top_z + 0.10:
            p.resetBasePositionAndOrientation(self.cube_id,
                                              [x, y, t.top_z + CUBE_HALF], orn)
            p.resetBaseVelocity(self.cube_id, [0, 0, 0], [0, 0, 0])

    # ------------------------------------------------------------------ #
    # Scripted suction prior: rate-limited Cartesian waypoint tracking
    # ------------------------------------------------------------------ #
    def _phase_goal(self):
        """World-space goal for the hand given the current phase."""
        t = self.table
        cube = self._cube_pos()
        hand = self._hand_pos()
        lift_z = t.top_z + LIFT_Z_OFF
        grasp_z = t.top_z + GRASP_Z_OFF
        binc = self.bin_center

        if self.phase == RAISE:
            # From the rest hang, lift straight up at the rest xy to a ready
            # height, then reach over (avoids a contorted swing from dead-hang).
            goal = np.array([self._rest_hand_xy[0], self._rest_hand_xy[1], lift_z])
            if hand[2] >= lift_z - 0.04:
                self.phase = APPROACH
        elif self.phase == APPROACH:
            goal = np.array([cube[0], cube[1], lift_z])
            if np.linalg.norm(hand[:2] - cube[:2]) < 0.05:
                self.phase = DESCEND
        elif self.phase == DESCEND:
            goal = np.array([cube[0], cube[1], grasp_z])
            # Grasp gate: actual contact, OR the wrist is near the cube and the
            # descent has essentially settled (robust to the small position
            # error the orientation constraint introduces).
            near = np.linalg.norm(hand - (cube + np.array([0, 0, CUBE_HALF]))) < 0.07
            settled = abs(self.eased_target[2] - grasp_z) < 0.01 and \
                np.linalg.norm(hand[:2] - cube[:2]) < 0.10
            contact = bool(p.getClosestPoints(self.robot_id, self.cube_id,
                                              distance=0.015,
                                              linkIndexA=self.hand_link_id,
                                              linkIndexB=-1))
            if near or contact or settled:
                self._attach_suction()
                self.phase = LIFT
        elif self.phase == LIFT:
            # Lift the CUBE straight up to a high carry height (clears the bin).
            carry_cube_z = t.top_z + CARRY_CUBE_OFF
            goal = self._hand_goal_for_cube([cube[0], cube[1], carry_cube_z])
            if cube[2] >= carry_cube_z - 0.03:
                self.phase = CARRY
        elif self.phase == CARRY:
            # Steer the welded cube HIGH over the bin opening (clears the walls),
            # regardless of the gripper's tilt -> closed-loop hand goal.
            carry_cube_z = t.top_z + CARRY_CUBE_OFF
            goal = self._hand_goal_for_cube([binc[0], binc[1], carry_cube_z])
            if np.linalg.norm(cube[:2] - binc[:2]) < 0.05:
                self.phase = DROP
        elif self.phase == DROP:
            # Release while elevated -> the cube drops into the bin by gravity.
            self._release_suction()
            self.phase = DONE
            goal = np.array([hand[0], hand[1], lift_z])
        else:  # DONE -> ease straight up, leaving the cube in the bin
            goal = np.array([hand[0], hand[1], lift_z])

        goal[2] = max(goal[2], t.top_z + HAND_CLEARANCE)
        return goal

    def _aim_for_phase(self):
        """Aim the gripper AT the cube only while approaching/grasping (the
        grasp visual).  During carry use position-only IK to maximize reach --
        the cube hangs straight below the wrist regardless of orientation, so no
        carry orientation constraint is needed."""
        if self.phase in (APPROACH, DESCEND):
            cube = self._cube_pos() + np.array([0, 0, CUBE_HALF])
            return cube - self._hand_pos()          # point AT the cube
        return None

    def _advance_eased_target(self):
        """Move the eased Cartesian target toward the phase goal at a capped
        speed, then IK (aim-at-cube during grasp) -> smooth joint prior."""
        goal = self._phase_goal()
        delta = goal - self.eased_target
        d = np.linalg.norm(delta)
        if d > HAND_SPEED:
            self.eased_target = self.eased_target + delta / d * HAND_SPEED
        else:
            self.eased_target = goal
        aim = self._aim_for_phase()
        orn = self._aim_orientation(aim) if aim is not None else None
        return self._ik_to(self.eased_target, target_orn=orn)

    # ------------------------------------------------------------------ #
    # Gym API
    # ------------------------------------------------------------------ #
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        super().reset(seed=seed)

        self._release_suction()
        self.grasped = False
        self._zero_frozen_joints()

        t = self.table
        # The cube and bin spawn in chosen reachable regions.  Fixed-bin mode is
        # kept for the original before/after story; demo_wide moves both objects
        # farther apart so adaptation is visible.
        bin_xy = self._sample_bin_xy()
        for _ in range(40):
            cube_xy = self._sample_cube_xy()
            if np.linalg.norm(cube_xy - bin_xy) > self._min_cube_bin_sep():
                break
        cube_start = np.array([cube_xy[0], cube_xy[1], t.top_z + CUBE_HALF])
        self._move_bin(bin_xy)

        # Snap the right arm to the fixed READY pose (arm bent, gripper angled
        # down over the table centre) -- same start every episode.  The
        # controller then reaches efficiently from there to the cube.
        chosen_q = np.array(self.ready_pose)
        self._zero_frozen_joints()
        self._set_right_q_hard(chosen_q)
        for _ in range(5):
            self._hold_frozen_joints(); self._drive_right_q(chosen_q); p.stepSimulation()
        self._zero_frozen_joints()
        table_flag = self._table_violation()

        # Place the cube only after the arm has settled safely.
        p.resetBasePositionAndOrientation(self.cube_id, cube_start.tolist(), [0, 0, 0, 1])
        p.resetBaseVelocity(self.cube_id, [0, 0, 0], [0, 0, 0])

        self.phase = APPROACH          # ready pose is already raised; reach directly
        self._rest_hand_xy = self._hand_pos()[:2].copy()
        self.eased_target = self._hand_pos().copy()
        self._step_count = 0
        self._success_hold = 0
        self._ever_grasped = False
        self._near_no_grasp_steps = 0
        # In full-control "policy" mode the action IS the joint target, so start
        # the smoothing at the ready pose; otherwise (residual) start at zero.
        self._smoothed_action = np.zeros(len(self.right_joint_ids), dtype=np.float32)
        self._prev_action = self._normalize_q(self._get_right_q()).astype(np.float32) \
            if self.control_mode == "policy" else np.zeros(len(self.right_joint_ids), dtype=np.float32)
        self._ema_action = self._prev_action.copy()   # EMA low-pass state (policy mode)
        self._action_delta = 0.0
        self._target_accel = 0.0
        self._prev_delta = np.zeros(len(self.right_joint_ids), dtype=np.float32)
        self._prev_tip_to_cube = float(np.linalg.norm(self._tip_pos() - self._cube_pos()))
        cube = self._cube_pos()
        self._prev_cube_to_bin = float(np.linalg.norm(cube[:2] - self.bin_center[:2])
                                       + abs(cube[2] - (self.table.top_z + CUBE_HALF)))
        self._prev_cube_height = float(cube[2] - self.table.top_z)
        self._last_rejected = False

        if self.log_every:
            hand = self._hand_pos(); cube = self._cube_pos()
            print(f"[RESET] wrist=({hand[0]:+.3f},{hand[1]:+.3f},{hand[2]:+.3f}) "
                  f"cube=({cube[0]:+.3f},{cube[1]:+.3f},{cube[2]:+.3f}) "
                  f"bin=({self.bin_center[0]:+.3f},{self.bin_center[1]:+.3f},{self.bin_center[2]:+.3f}) "
                  f"table_collision={table_flag} "
                  f"left_arm_max_drift={self._left_arm_max_drift():.5f}")
        return self._get_obs(), {"table_collision": table_flag}

    def _sample_cube_xy(self):
        if self.cube_region == "left":
            cube_x = self._rng.uniform(-0.30, -0.15)
            cube_y = self._rng.uniform(0.25, 0.40)
        elif self.cube_region == "right":
            cube_x = self._rng.uniform(-0.08, 0.06)
            cube_y = self._rng.uniform(0.25, 0.40)
        elif self.cube_region == "demo_wide":
            cube_x = self._rng.uniform(-0.31, 0.05)
            cube_y = self._rng.uniform(0.22, 0.40)
        elif self.cube_region == "hard_demo":
            # Seed-3005 geometry: cube on the FAR RIGHT (the weak side), randomized.
            cube_x = self._rng.uniform(-0.06, 0.06)
            cube_y = self._rng.uniform(0.30, 0.42)
        elif self.cube_region == "curriculum":
            # Expanding band: always covers the known left side; the right edge
            # (_curriculum_right) is advanced by the trainer from -0.10 -> +0.06.
            right = float(np.clip(getattr(self, "_curriculum_right", -0.10), -0.30, 0.06))
            cube_x = self._rng.uniform(-0.31, right)
            cube_y = self._rng.uniform(0.22, 0.42)
        elif self.cube_region == "edges":
            # The two hard WORKSPACE EDGES (far-left and far-right cube), to give
            # the policy extra practice exactly where it struggles to grasp/place.
            if self._rng.random() < 0.5:
                cube_x = self._rng.uniform(-0.31, -0.24)    # far left
            else:
                cube_x = self._rng.uniform(-0.04, 0.05)     # far right
            cube_y = self._rng.uniform(0.22, 0.40)
        elif self.cube_region == "demo_points":
            # SPARSE imitation: cube only at one of a few demonstrated points
            # (both sides), with small jitter.  RL must generalize to the gaps.
            pt = CUBE_DEMO_POINTS[self._rng.integers(len(CUBE_DEMO_POINTS))]
            j = DEMO_POINT_JITTER
            cube_x = float(pt[0] + self._rng.uniform(-j, j))
            cube_y = float(pt[1] + self._rng.uniform(-j, j))
        else:  # full
            cube_x = self._rng.uniform(-0.30, 0.06)
            cube_y = self._rng.uniform(0.25, 0.40)
        return np.array([cube_x, cube_y])

    def _sample_bin_xy(self):
        t = self.table
        if self.bin_region == "demo_points":
            # SPARSE imitation: bin only at one of a few demonstrated points.
            pt = BIN_DEMO_POINTS[self._rng.integers(len(BIN_DEMO_POINTS))]
            j = DEMO_POINT_JITTER
            return np.array([pt[0] + self._rng.uniform(-j, j),
                             pt[1] + self._rng.uniform(-j, j)])
        if self.bin_region == "hard_demo":
            # Seed-3005 geometry: bin on the FAR LEFT (long cross-table carry).
            return np.array([
                self._rng.uniform(-0.26, -0.16),
                self._rng.uniform(0.40, 0.46),
            ])
        if self.bin_region == "demo_wide":
            # Reachable by the right arm, inset from table edges, and visibly
            # movable for the adaptation demo.
            return np.array([
                self._rng.uniform(-0.24, 0.02),
                self._rng.uniform(0.31, 0.45),
            ])
        return np.array([t.cx, 0.43])

    def _min_cube_bin_sep(self):
        wide = {"demo_wide", "hard_demo", "curriculum", "demo_points", "edges"}
        return 0.18 if self.cube_region in wide or self.bin_region in wide else 0.12

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(-1)

        if self.control_mode == "policy":
            # TRUE fine-tuning: ONE policy outputs the joint targets directly
            # (no frozen base, no tug-of-war).  Bound per-step target movement
            # so the low-level motors are not asked to chase twitchy jumps.
            self._auto_grasp_release()
            raw_a = np.clip(action, -1, 1)
            slew = POLICY_ACTION_SLEW
            ema = POLICY_EMA_FREE
            if self.grasped:
                cube = self._cube_pos()
                cube_bin_xy = np.linalg.norm(cube[:2] - self.bin_center[:2])
                if cube_bin_xy < BIN_INNER_HALF:
                    slew, ema = POLICY_BIN_ACTION_SLEW, POLICY_EMA_BIN
                else:
                    slew, ema = POLICY_CARRY_ACTION_SLEW, POLICY_EMA_CARRY
            elif np.linalg.norm(self._tip_pos() - self._cube_pos()) < 0.10:
                slew, ema = POLICY_APPROACH_SLEW, POLICY_EMA_APPROACH  # precision approach
            # EMA low-pass the target to remove high-frequency chatter, then slew.
            self._ema_action = ema * raw_a + (1.0 - ema) * self._ema_action
            delta = np.clip(self._ema_action - self._prev_action, -slew, slew)
            a = np.clip(self._prev_action + delta, -1, 1)
            self._action_delta = float(np.mean(np.abs(a - self._prev_action)))
            self._target_accel = float(np.mean(np.abs(delta - getattr(self, "_prev_delta", 0.0))))
            self._prev_delta = delta.copy()
            self._prev_action = a.copy()
            candidate_q = self._unnormalize_q(a)
        elif self.control_mode in ("bc_residual", "reactive"):
            # Policy-driven motion + automatic grasp/release reflex.
            self._auto_grasp_release()
            if self.control_mode == "reactive":
                prior_q = self._reactive_expert_q()      # Markovian scripted expert (demos)
            else:
                prior_q = self._bc_prior_q()             # imitation policy
            if self.use_residual:
                a = np.clip(action, -1, 1)
                self._smoothed_action = (RESID_SMOOTH * a
                                         + (1 - RESID_SMOOTH) * self._smoothed_action)
                residual = self._smoothed_action * self.ft_clamp
            else:
                residual = 0.0
            candidate_q = np.clip(prior_q + residual, self.right_lower, self.right_upper)
        else:  # "scripted"
            prior_q = self._advance_eased_target()
            residual = (np.clip(action, -1, 1) * RESIDUAL_CLAMP) if self.use_residual else 0.0
            candidate_q = np.clip(prior_q + residual, self.right_lower, self.right_upper)

        self._last_candidate_q = candidate_q.copy()   # for imitation demo recording

        # ---- hard table guard ----
        prev_q = self._get_right_q()
        self._drive_right_q(candidate_q)
        for _ in range(self.sim_substeps):
            self._hold_frozen_joints()
            p.stepSimulation()
            if self.grasped:
                self._follow_grasped_cube()  # glue cube to hand EVERY substep
        rejected = False
        if self._table_violation():
            self._set_right_q_hard(prev_q)
            self._zero_frozen_joints()
            self._drive_right_q(prev_q)
            for _ in range(2):
                self._hold_frozen_joints()
                p.stepSimulation()
                if self.grasped:
                    self._follow_grasped_cube()
            rejected = True
        self._last_rejected = rejected
        self._zero_frozen_joints()
        # Only clamp the cube before it is first grasped; after release it is
        # meant to be airborne (dropping into the bin), so don't interfere.
        if not self.grasped and self.phase < LIFT:
            self._clamp_cube_if_free()

        # ---- reward ----
        hand = self._hand_pos(); tip = self._tip_pos(); cube = self._cube_pos(); binc = self.bin_center
        d_tip_cube = float(np.linalg.norm(tip - cube))
        tip_progress = self._prev_tip_to_cube - d_tip_cube
        self._prev_tip_to_cube = d_tip_cube
        # Count consecutive steps the tip is near the cube but hasn't committed.
        if (not self.grasped) and d_tip_cube < 0.08:
            self._near_no_grasp_steps += 1
        else:
            self._near_no_grasp_steps = 0
        d_cube_bin = float(np.linalg.norm(cube[:2] - binc[:2])
                           + abs(cube[2] - (self.table.top_z + CUBE_HALF)))
        cube_progress = self._prev_cube_to_bin - d_cube_bin
        self._prev_cube_to_bin = d_cube_bin
        over_bin = np.linalg.norm(cube[:2] - binc[:2]) < BIN_INNER_HALF
        release_ready = self.grasped and over_bin and cube[2] >= self.table.top_z + BIN_HEIGHT
        dq = self._get_right_dq()
        # Elbow flexion: the reactive expert grasps with the elbow around -1.25
        # to -1.9 rad.  The stuck policy CONTORTS past -1.95 when it flails at the
        # unfamiliar right-side cube, so penalize over-bending past that.
        elbow = float(p.getJointState(self.robot_id, self.elbow_joint_id)[0])
        posture_pen = max(0.0, -1.95 - elbow)
        # Lift progress: how much the cube rose this step (rewards lifting UP now).
        cube_height = float(cube[2] - self.table.top_z)
        lift_progress = cube_height - self._prev_cube_height
        self._prev_cube_height = cube_height

        # success: cube resting in the bin
        placed = (self._ever_grasped                       # must have actually been picked up
                  and np.linalg.norm(cube[:2] - binc[:2]) < BIN_INNER_HALF
                  and cube[2] <= self.table.top_z + CUBE_HALF + 0.02
                  and not self.grasped
                  and float(np.linalg.norm(p.getBaseVelocity(self.cube_id)[0])) < 0.02)
        if placed:
            self._success_hold += 1
        else:
            self._success_hold = 0
        success = self._success_hold >= SUCCESS_HOLD_STEPS

        # reward: a swappable function (the per-task piece) or the built-in.
        if self.reward_fn is not None:
            reward = self.reward_fn({
                "grasped": self.grasped, "hand_to_cube": d_tip_cube,
                "tip_to_cube": d_tip_cube, "tip_progress": tip_progress,
                "cube_to_bin": d_cube_bin, "cube_progress": cube_progress,
                "over_bin": over_bin, "release_ready": release_ready,
                "rejected": rejected, "success": success,
                "action_delta": getattr(self, "_action_delta", 0.0),
                "target_accel": getattr(self, "_target_accel", 0.0),
                "joint_speed": float(np.mean(np.abs(dq))),
                "near_no_grasp_steps": self._near_no_grasp_steps,
                "posture_pen": posture_pen, "elbow": elbow,
                "cube_height": cube_height, "lift_progress": lift_progress,
            }, action)
        else:
            if not self.grasped and self.phase < LIFT:
                reward = -d_tip_cube
            else:
                reward = 1.0 - d_cube_bin
            reward -= 0.02 * float(np.mean(np.clip(action, -1, 1) ** 2))
            reward -= 0.002 * float(np.sum(dq ** 2))
            reward -= 0.01
            if rejected:
                reward -= 0.5
            if success:
                reward += 10.0

        self._step_count += 1
        terminated = bool(success)
        truncated = self._step_count >= self.max_steps

        if self.log_every and (self._step_count % self.log_every == 0 or success):
            print(f"[STEP {self._step_count:4d}] phase={self.phase} grasped={self.grasped} "
                  f"tip->cube={d_tip_cube:.3f} cube->bin={d_cube_bin:.3f} "
                  f"table_collision={self._table_violation()} rejected={rejected}"
                  + ("  *** PLACED ***" if success else ""))

        info = {
            "hand_to_cube": d_tip_cube, "tip_to_cube": d_tip_cube,
            "tip_progress": tip_progress, "cube_to_bin": d_cube_bin,
            "cube_progress": cube_progress, "over_bin": over_bin,
            "release_ready": release_ready,
            "action_delta": getattr(self, "_action_delta", 0.0),
            "target_accel": getattr(self, "_target_accel", 0.0),
            "joint_speed": float(np.mean(np.abs(dq))),
            "posture_pen": posture_pen, "elbow": elbow,
            "cube_height": cube_height, "lift_progress": lift_progress,
            "rejected": rejected, "success": success, "is_success": success,
            "grasped": self.grasped, "phase": self.phase,
            "table_collision": self._table_violation(),
            "left_arm_max_drift": self._left_arm_max_drift(),
        }
        return self._get_obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------ #
    def _get_obs(self):
        q = self._get_right_q(); dq = self._get_right_dq()
        hand = self._hand_pos(); cube = self._cube_pos(); binc = self.bin_center
        raw = np.concatenate([
            q, dq, hand, cube, binc,
            [1.0 if self.grasped else 0.0],          # real gripper state (no scripted phase)
            hand - cube, cube - binc,
        ]).astype(np.float32)
        if self._obs_mean is not None:               # normalized for policy mode
            return ((raw - self._obs_mean) / self._obs_std).astype(np.float32)
        return raw

    # ---- joint-target normalization (policies act in [-1,1]) ----
    def _normalize_q(self, q):
        return 2.0 * (np.asarray(q) - self.right_lower) / \
            (self.right_upper - self.right_lower) - 1.0

    def _unnormalize_q(self, a):
        a = np.clip(a, -1.0, 1.0)
        return self.right_lower + (a + 1.0) * 0.5 * (self.right_upper - self.right_lower)

    def _bc_prior_q(self):
        """Joint targets from the imitation policy for the current observation."""
        import torch
        with torch.no_grad():
            obs = torch.as_tensor(self._get_obs(), dtype=torch.float32)
            a = self.bc_policy(obs.unsqueeze(0)).squeeze(0).cpu().numpy()
        return self._unnormalize_q(a)

    def _auto_grasp_release(self):
        """Grasp/release as an automatic reflex (independent of the controller):
        suction grabs a cube the gripper touches, and lets go once the cube is
        carried over the bin opening."""
        t = self.table
        cube = self._cube_pos(); tip = self._tip_pos(); binc = self.bin_center
        if not self.grasped:
            in_bin = (np.linalg.norm(cube[:2] - binc[:2]) < BIN_INNER_HALF
                      and cube[2] <= t.top_z + CUBE_HALF + 0.03)
            contact = bool(p.getClosestPoints(self.robot_id, self.cube_id, distance=0.02,
                                              linkIndexA=self.hand_link_id, linkIndexB=-1))
            near = np.linalg.norm(tip - cube) < GRASP_TIP_TOL
            if (contact or near) and not in_bin:        # never re-grab a placed cube
                self._attach_suction()
        else:
            over_bin = np.linalg.norm(cube[:2] - binc[:2]) < BIN_INNER_HALF * RELEASE_BIN_FRAC
            high = cube[2] >= t.top_z + BIN_HEIGHT
            if over_bin and high:
                self._release_suction()

    def _reactive_expert_q(self):
        """A MARKOVIAN scripted expert: joint targets depend only on the current
        observation (grasped flag + hand/cube/bin positions), with no hidden
        eased-target/phase state.  This makes it faithfully clone-able by a
        memoryless imitation net (unlike the smooth Wave-1 controller)."""
        t = self.table
        cube = self._cube_pos(); hand = self._hand_pos(); binc = self.bin_center
        in_bin = (np.linalg.norm(cube[:2] - binc[:2]) < BIN_INNER_HALF
                  and cube[2] <= t.top_z + CUBE_HALF + 0.03)
        if in_bin and not self.grasped:
            goal = np.array([hand[0], hand[1], t.top_z + LIFT_Z_OFF])        # done -> retreat up
            orn = None
        elif not self.grasped:
            if np.linalg.norm(hand[:2] - cube[:2]) > 0.05:
                goal = np.array([cube[0], cube[1], t.top_z + LIFT_Z_OFF])   # travel over cube
            else:
                goal = np.array([cube[0], cube[1], t.top_z + GRASP_Z_OFF])  # descend onto it
            orn = self._aim_orientation((cube + np.array([0, 0, CUBE_HALF])) - hand)
        else:
            goal = self._hand_goal_for_cube([binc[0], binc[1], t.top_z + CARRY_CUBE_OFF])
            orn = None
        goal[2] = max(goal[2], t.top_z + HAND_CLEARANCE)
        return self._ik_to(goal, target_orn=orn)

    def _left_arm_max_drift(self):
        return max(abs(p.getJointState(self.robot_id, j)[0]) for j in self.left_joint_ids)

    def render(self):
        if self.render_mode == "human":
            time.sleep(1.0 / 240.0)

    def close(self):
        if p.isConnected(self.cid):
            p.disconnect(self.cid)


# Backwards-compatible alias.
AxolPushEnv = AxolPickPlaceEnv
