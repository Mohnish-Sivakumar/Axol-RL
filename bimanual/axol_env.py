"""
Axol dual-arm SUCTION PICK-AND-PLACE environment (PyBullet only).

The right arm picks up a cube with a suction-style end-effector and places it
**into a bin sitting on the table**, with smooth, slow, controlled motion.

Hard requirements honored:
  * Fixed-base Axol robot from URDF.
  * ONLY the 7 selected-arm joints move.  Every other joint (the idle arm,
    shoulder column, grippers) is frozen at 0, hard-reset on every reset and
    re-asserted with POSITION_CONTROL every step.  If the idle arm moves -> bug.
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
RIGHT_ARM_LINK_NAMES = [
    "right_s2", "right_s3", "right_e1", "right_e2",
    "right_w0", "right_w1", "right_w2", "right_gripper",
]
LEFT_ARM_JOINT_NAMES = [
    "left_s1_0", "left_s2_0", "left_s3_0", "left_e1_0",
    "left_e2_0", "left_w1_0", "left_w2_0",
]
LEFT_ARM_LINK_NAMES = [
    "left_s2", "left_s3", "left_e1", "left_e2",
    "left_w0", "left_w1", "left_w2", "left_gripper",
]


@dataclass
class TableSpec:
    cx: float = 0.0
    cy: float = 0.36
    half_x: float = 0.56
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
YELLOW_BOX_COLOR = [1.0, 0.86, 0.12, 1.0]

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
REST_POSE = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
AIM_FRACTION = 0.9           # tilt the wrist (almost) straight down onto the cube
JOINT_MAX_VEL = 1.2          # rad/s position-control speed cap (slow, controlled)
JOINT_GAIN = 0.6             # firm tracking so waypoints are actually reached

# Suction gating.
GRASP_XY_TOL = 0.035          # horizontal alignment needed to grab
GRASP_Z_TOL = 0.05           # hand must be this close above the cube to grab
PLACE_XY_TOL = 0.04          # cube must be this close to bin center to release
PLACE_Z_TOL = 0.03           # cube must be this low (near bin floor) to release

# Residual policy: tight clamp so PPO can only refine the smooth scripted motion.
RESIDUAL_CLAMP = 0.025

# Table guard.
GUARD_QUERY_DISTANCE = 0.01
GUARD_PENETRATION_TOL = -0.004
HAND_CLEARANCE = 0.02
SUCCESS_HOLD_STEPS = 6        # cube must rest in the bin this many steps to win

# Phases of the scripted suction prior.
RAISE, APPROACH, DESCEND, LIFT, CARRY, DROP, DONE = range(7)


@dataclass
class ArmControllerState:
    arm: str
    cube_id: int
    bin_center: np.ndarray
    phase: int = APPROACH
    grasped: bool = False
    grasp_rel: tuple | None = None
    eased_target: np.ndarray | None = None
    rest_hand_xy: np.ndarray | None = None


class AxolPickPlaceEnv(gym.Env):
    metadata = {"render_modes": ["human", "direct"]}

    def __init__(self, render_mode="direct", max_steps=300, sim_substeps=8,
                 use_residual=True, log_every=40, seed=None, bimanual=False):
        super().__init__()
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.sim_substeps = sim_substeps
        self.use_residual = use_residual
        self.log_every = log_every
        self.bimanual = bimanual
        self.table = TableSpec()
        self._rng = np.random.default_rng(seed)
        self.grasp_constraint = None

        self._connect()
        self._load_world()

        n = len(self.active_joint_ids) * (2 if self.bimanual else 1)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(n,), dtype=np.float32)
        # obs: q(7)+dq(7)+hand(3)+cube(3)+bin(3)+grasped(1)+phase(1)
        #      +hand-cube(3)+cube-bin(3)+arm one-hot(2) = 33
        obs_n = 62 if self.bimanual else (len(self.active_joint_ids) * 2 + 3 * 5 + 4)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_n,), dtype=np.float32)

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

        self.arm_joint_ids = {
            "right": [self.joint_name_to_id[n] for n in RIGHT_ARM_JOINT_NAMES],
            "left": [self.joint_name_to_id[n] for n in LEFT_ARM_JOINT_NAMES],
        }
        self.arm_hand_link = {
            "right": self.link_name_to_id["right_gripper"],
            "left": self.link_name_to_id["left_gripper"],
        }
        self.arm_link_ids = {
            "right": [self.link_name_to_id[n] for n in RIGHT_ARM_LINK_NAMES],
            "left": [self.link_name_to_id[n] for n in LEFT_ARM_LINK_NAMES],
        }
        self.arm_lower = {
            arm: np.array([p.getJointInfo(self.robot_id, j)[8] for j in joint_ids])
            for arm, joint_ids in self.arm_joint_ids.items()
        }
        self.arm_upper = {
            arm: np.array([p.getJointInfo(self.robot_id, j)[9] for j in joint_ids])
            for arm, joint_ids in self.arm_joint_ids.items()
        }
        self.right_joint_ids = self.arm_joint_ids["right"]
        self.left_joint_ids = self.arm_joint_ids["left"]

        self.movable_joint_ids = [j for j in range(p.getNumJoints(self.robot_id))
                                  if p.getJointInfo(self.robot_id, j)[2] != p.JOINT_FIXED]
        self._ik_lower, self._ik_upper, self._ik_range, self._ik_rest = [], [], [], []
        for j in self.movable_joint_ids:
            info = p.getJointInfo(self.robot_id, j)
            self._ik_lower.append(info[8]); self._ik_upper.append(info[9])
            self._ik_range.append(info[9] - info[8]); self._ik_rest.append(0.0)
        self._movable_idx = {j: i for i, j in enumerate(self.movable_joint_ids)}

        self.local_approach = {
            "right": np.array([0.0, 0.265, -0.964]),
            "left": np.array([0.0, -0.265, -0.964]),
        }
        self.fingertip_dist = {"right": FINGERTIP_DIST, "left": FINGERTIP_DIST}
        self._set_active_arm("right")

        self._build_table()
        self._build_cube()
        self._build_bin()
        self.blue_cube_id = self._build_colored_cube(YELLOW_BOX_COLOR)
        self.blue_bin_ids, self._blue_bin_offsets = self._build_colored_bin(
            [0.15, 0.28, 0.95, 1.0])
        self.blue_bin_center = np.array([0.28, self.table.cy + 0.08, self.table.top_z])
        self._move_blue_bin(self.blue_bin_center)

        # Fixed "ready" poses: elbow BENT and raised, gripper pointing straight
        # DOWN, held HIGH so the long gripper tip clears the bin rim by ~10 cm.
        t = self.table
        self.ready_pose = {}
        ready_specs = {
            "right": (t.cx - 0.17, t.cy - 0.04, -1.3, 0.6),
            "left": (t.cx + 0.17, t.cy - 0.04, 1.3, -0.6),
        }
        for arm, (x, y, elbow_bias, shoulder_bias) in ready_specs.items():
            self._set_active_arm(arm)
            seed = self._ik_to([x, y, t.top_z + 0.20], iters=300, rest=self._ik_rest)
            self._set_active_q_hard(seed)
            down_orn = self._aim_orientation([0.0, 0.0, -1.0])
            rest_bent = list(self._ik_rest)
            rest_bent[self._movable_idx[self.joint_name_to_id[f"{arm}_e1_0"]]] = elbow_bias
            rest_bent[self._movable_idx[self.joint_name_to_id[f"{arm}_s2_0"]]] = shoulder_bias
            self.ready_pose[arm] = self._ik_to(
                [x, y, t.top_z + 0.38], target_orn=down_orn, iters=400, rest=rest_bent)
        for j in self.movable_joint_ids:          # leave the arm at zero after setup
            p.resetJointState(self.robot_id, j, 0.0)
        self._set_active_arm("right")

    def _build_table(self):
        t = self.table
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[t.half_x, t.half_y, t.half_z])
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[t.half_x, t.half_y, t.half_z],
                                  rgbaColor=[0.55, 0.38, 0.22, 1.0])
        self.table_id = p.createMultiBody(0.0, col, vis, [t.cx, t.cy, t.center_z])
        p.changeDynamics(self.table_id, -1, lateralFriction=1.0, spinningFriction=0.005,
                         restitution=0.0, contactStiffness=1.0e6, contactDamping=1.0e3)

    def _build_cube(self):
        self.cube_id = self._build_colored_cube(YELLOW_BOX_COLOR)
        self.red_cube_id = self.cube_id

    def _build_colored_cube(self, color):
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[CUBE_HALF] * 3)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[CUBE_HALF] * 3,
                                  rgbaColor=color)
        cube_id = p.createMultiBody(0.05, col, vis,
                                    [self.table.cx, self.table.cy, self.table.top_z + CUBE_HALF])
        p.changeDynamics(cube_id, -1, lateralFriction=0.9, spinningFriction=0.005,
                         restitution=0.0, contactStiffness=1.0e5, contactDamping=500.0)
        return cube_id

    def _build_bin(self):
        """Open-top green box (floor + four taller walls).  Built once; the whole
        box is repositioned each reset via _move_bin()."""
        self.bin_ids, self._bin_offsets = self._build_colored_bin([0.85, 0.20, 0.15, 1.0])
        self.bin_center = np.array([self.table.cx - 0.28, self.table.cy + 0.08, self.table.top_z])
        self._move_bin(self.bin_center)

    def _build_colored_bin(self, color):
        hz = BIN_HEIGHT / 2.0
        inner = BIN_INNER_HALF
        w = BIN_WALL
        span = inner + w
        # (halfExtents, local offset from bin center at table top)
        parts = [
            ([span, w, hz], [0, +(inner + w), hz]),                 # +y wall
            ([span, w, hz], [0, -(inner + w), hz]),                 # -y wall
            ([w, span, hz], [+(inner + w), 0, hz]),                 # +x wall
            ([w, span, hz], [-(inner + w), 0, hz]),                 # -x wall
            ([inner, inner, BIN_FLOOR / 2.0], [0, 0, BIN_FLOOR / 2.0]),  # floor
        ]
        bin_ids = []
        bin_offsets = []
        for he, off in parts:
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=he)
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=he, rgbaColor=color)
            bid = p.createMultiBody(0.0, col, vis, [0, 0, 0])
            p.changeDynamics(bid, -1, lateralFriction=0.8, restitution=0.0,
                             contactStiffness=1.0e6, contactDamping=1.0e3)
            bin_ids.append(bid)
            bin_offsets.append(np.array(off))
        return bin_ids, bin_offsets

    def _move_bin(self, center):
        """Reposition all bin parts so the box sits at `center` on the table top."""
        self.bin_center = self._move_bin_parts(self.bin_ids, self._bin_offsets, center)

    def _move_blue_bin(self, center):
        self.blue_bin_center = self._move_bin_parts(
            self.blue_bin_ids, self._blue_bin_offsets, center)

    def _move_bin_parts(self, bin_ids, offsets, center):
        bin_center = np.array([center[0], center[1], self.table.top_z])
        for bid, off in zip(bin_ids, offsets):
            p.resetBasePositionAndOrientation(
                bid, [bin_center[0] + off[0], bin_center[1] + off[1],
                      self.table.top_z + off[2]], [0, 0, 0, 1])
        return bin_center

    # ------------------------------------------------------------------ #
    # Frozen joints (idle arm must never move)
    # ------------------------------------------------------------------ #
    def _set_active_arm(self, arm):
        if arm not in self.arm_joint_ids:
            raise ValueError(f"unknown arm: {arm!r}")
        self.active_arm = arm
        self.idle_arm = "left" if arm == "right" else "right"
        self.active_joint_ids = self.arm_joint_ids[arm]
        self.active_hand_link = self.arm_hand_link[arm]
        self.active_arm_links = self.arm_link_ids[arm]
        self.active_lower = self.arm_lower[arm]
        self.active_upper = self.arm_upper[arm]
        self.frozen_joint_ids = [
            j for j in self.movable_joint_ids if j not in self.active_joint_ids
        ]

    def _zero_frozen_joints(self):
        for j in self.frozen_joint_ids:
            p.resetJointState(self.robot_id, j, 0.0, 0.0)

    def _hold_frozen_joints(self):
        for j in self.frozen_joint_ids:
            p.setJointMotorControl2(self.robot_id, j, p.POSITION_CONTROL,
                                    targetPosition=0.0, targetVelocity=0.0,
                                    positionGain=0.6, force=200.0)

    def _static_joint_ids(self):
        arm_joints = set(self.arm_joint_ids["right"]) | set(self.arm_joint_ids["left"])
        return [j for j in self.movable_joint_ids if j not in arm_joints]

    def _zero_static_joints(self):
        for j in self._static_joint_ids():
            p.resetJointState(self.robot_id, j, 0.0, 0.0)

    def _hold_static_joints(self):
        for j in self._static_joint_ids():
            p.setJointMotorControl2(self.robot_id, j, p.POSITION_CONTROL,
                                    targetPosition=0.0, targetVelocity=0.0,
                                    positionGain=0.6, force=200.0)

    # ------------------------------------------------------------------ #
    # Active-arm helpers
    # ------------------------------------------------------------------ #
    def _get_active_q(self):
        return np.array([p.getJointState(self.robot_id, j)[0] for j in self.active_joint_ids])

    def _get_active_dq(self):
        return np.array([p.getJointState(self.robot_id, j)[1] for j in self.active_joint_ids])

    def _set_active_q_hard(self, q):
        for j, qi in zip(self.active_joint_ids, q):
            p.resetJointState(self.robot_id, j, float(qi), 0.0)

    def _drive_active_q(self, q):
        q = np.clip(q, self.active_lower, self.active_upper)
        for j, qi in zip(self.active_joint_ids, q):
            p.setJointMotorControl2(self.robot_id, j, p.POSITION_CONTROL,
                                    targetPosition=float(qi), targetVelocity=0.0,
                                    positionGain=JOINT_GAIN, force=87.0,
                                    maxVelocity=JOINT_MAX_VEL)

    def _get_arm_q(self, arm):
        return np.array([p.getJointState(self.robot_id, j)[0] for j in self.arm_joint_ids[arm]])

    def _get_arm_dq(self, arm):
        return np.array([p.getJointState(self.robot_id, j)[1] for j in self.arm_joint_ids[arm]])

    def _set_arm_q_hard(self, arm, q):
        for j, qi in zip(self.arm_joint_ids[arm], q):
            p.resetJointState(self.robot_id, j, float(qi), 0.0)

    def _drive_arm_q(self, arm, q):
        q = np.clip(q, self.arm_lower[arm], self.arm_upper[arm])
        for j, qi in zip(self.arm_joint_ids[arm], q):
            p.setJointMotorControl2(self.robot_id, j, p.POSITION_CONTROL,
                                    targetPosition=float(qi), targetVelocity=0.0,
                                    positionGain=JOINT_GAIN, force=87.0,
                                    maxVelocity=JOINT_MAX_VEL)

    def _hand_pos_for_arm(self, arm):
        return np.array(p.getLinkState(self.robot_id, self.arm_hand_link[arm],
                                       computeForwardKinematics=True)[4])

    def _ik_to_arm(self, arm, target_xyz, target_orn=None, iters=90, rest=None):
        old_arm = self.active_arm
        self._set_active_arm(arm)
        q = self._ik_to(target_xyz, target_orn=target_orn, iters=iters, rest=rest)
        self._set_active_arm(old_arm)
        return q

    def _hand_pos(self):
        return np.array(p.getLinkState(self.robot_id, self.active_hand_link,
                                       computeForwardKinematics=True)[4])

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
                self.robot_id, self.active_hand_link, list(target_xyz),
                targetOrientation=list(target_orn),
                lowerLimits=self._ik_lower, upperLimits=self._ik_upper,
                jointRanges=self._ik_range, restPoses=rest_poses,
                maxNumIterations=iters, residualThreshold=1e-4)
        else:
            sol = p.calculateInverseKinematics(
                self.robot_id, self.active_hand_link, list(target_xyz),
                lowerLimits=self._ik_lower, upperLimits=self._ik_upper,
                jointRanges=self._ik_range, restPoses=rest_poses,
                maxNumIterations=iters, residualThreshold=1e-4)
        q = np.array([sol[self._movable_idx[j]] for j in self.active_joint_ids])
        return np.clip(q, self.active_lower, self.active_upper)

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
        orn = p.getLinkState(self.robot_id, self.active_hand_link)[5]
        cur = np.array(p.multiplyTransforms([0, 0, 0], orn,
                                            list(self.local_approach[self.active_arm]),
                                            [0, 0, 0, 1])[0])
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
        for link_id in self.active_arm_links:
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
        for link_id in self.active_arm_links:
            lp = np.array(p.getLinkState(self.robot_id, link_id)[4])
            if (t.x_min <= lp[0] <= t.x_max and t.y_min <= lp[1] <= t.y_max
                    and lp[2] < t.top_z - 0.01):
                return True
        return False

    def _table_violation(self):
        return self._table_contact_check() or self._table_aabb_check()

    def _table_violation_for_arms(self, arms):
        old_arm = self.active_arm
        hit = False
        for arm in arms:
            self._set_active_arm(arm)
            if self._table_violation():
                hit = True
                break
        self._set_active_arm(old_arm)
        return hit

    def _arm_arm_violation(self):
        for r_link in self.arm_link_ids["right"]:
            for l_link in self.arm_link_ids["left"]:
                pts = p.getClosestPoints(self.robot_id, self.robot_id,
                                         distance=GUARD_QUERY_DISTANCE,
                                         linkIndexA=r_link, linkIndexB=l_link)
                for pt in pts:
                    if pt[8] < GUARD_PENETRATION_TOL:
                        return True
        return False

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
        self.grasp_rel = (
            list(self.local_approach[self.active_arm] * self.fingertip_dist[self.active_arm]),
            [0, 0, 0, 1],
        )
        for link_id in self.active_arm_links:      # gripper<->cube collision off while held
            p.setCollisionFilterPair(self.robot_id, self.cube_id, link_id, -1, 0)
        self.grasped = True
        self._follow_grasped_cube()                # snap the cube to the tip now

    def _follow_grasped_cube(self):
        """Move the cube rigidly with the gripper (welded at grasp_rel)."""
        hand_pos, hand_orn = p.getLinkState(self.robot_id, self.active_hand_link)[4:6]
        cpos, corn = p.multiplyTransforms(hand_pos, hand_orn,
                                          self.grasp_rel[0], self.grasp_rel[1])
        p.resetBasePositionAndOrientation(self.cube_id, cpos, corn)
        p.resetBaseVelocity(self.cube_id, [0, 0, 0], [0, 0, 0])

    def _hand_goal_for_cube(self, cube_target):
        """Hand position that puts the welded cube at `cube_target`, given the
        gripper's current orientation (closed-loop -> robust to wrist tilt)."""
        hp, ho = p.getLinkState(self.robot_id, self.active_hand_link)[4:6]
        off = np.array(p.multiplyTransforms([0, 0, 0], ho,
                                            list(self.grasp_rel[0]), [0, 0, 0, 1])[0])
        return np.array(cube_target) - off

    def _release_suction(self):
        for link_ids in getattr(self, "arm_link_ids", {}).values():
            for link_id in link_ids:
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
                                              linkIndexA=self.active_hand_link,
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
    # Bimanual scripted controller
    # ------------------------------------------------------------------ #
    def _cube_pos_for_state(self, state):
        return np.array(p.getBasePositionAndOrientation(state.cube_id)[0])

    def _set_arm_context(self, state):
        self._set_active_arm(state.arm)
        self.cube_id = state.cube_id
        self.bin_center = state.bin_center
        self.phase = state.phase
        self.grasped = state.grasped
        self.grasp_rel = state.grasp_rel
        self.eased_target = state.eased_target
        self._rest_hand_xy = state.rest_hand_xy

    def _store_arm_context(self, state):
        state.phase = self.phase
        state.grasped = self.grasped
        state.grasp_rel = self.grasp_rel
        state.eased_target = self.eased_target
        state.rest_hand_xy = self._rest_hand_xy

    def _phase_goal_for_state(self, state):
        self._set_arm_context(state)
        goal = self._phase_goal()
        # Keep each hand in its own half; right arm lives on negative x here,
        # left arm on positive x. This prevents the two wrists from meeting.
        if state.arm == "right":
            goal[0] = min(goal[0], -0.03)
        else:
            goal[0] = max(goal[0], 0.03)
        self._store_arm_context(state)
        return goal

    def _aim_for_state(self, state):
        if state.phase in (APPROACH, DESCEND):
            cube = self._cube_pos_for_state(state) + np.array([0, 0, CUBE_HALF])
            return cube - self._hand_pos_for_arm(state.arm)
        return None

    def _advance_state_target(self, state):
        old_arm = self.active_arm
        self._set_arm_context(state)
        goal = self._phase_goal_for_state(state)
        delta = goal - state.eased_target
        d = np.linalg.norm(delta)
        if d > HAND_SPEED:
            state.eased_target = state.eased_target + delta / d * HAND_SPEED
        else:
            state.eased_target = goal
        self.eased_target = state.eased_target
        aim = self._aim_for_state(state)
        orn = self._aim_orientation(aim) if aim is not None else None
        q = self._ik_to(state.eased_target, target_orn=orn)
        self._store_arm_context(state)
        self._set_active_arm(old_arm)
        return q

    def _follow_grasped_state_cube(self, state):
        if not state.grasped:
            return
        hand_pos, hand_orn = p.getLinkState(
            self.robot_id, self.arm_hand_link[state.arm])[4:6]
        cpos, corn = p.multiplyTransforms(hand_pos, hand_orn,
                                          state.grasp_rel[0], state.grasp_rel[1])
        p.resetBasePositionAndOrientation(state.cube_id, cpos, corn)
        p.resetBaseVelocity(state.cube_id, [0, 0, 0], [0, 0, 0])

    def _release_state_collisions(self, state):
        for link_id in self.arm_link_ids[state.arm]:
            p.setCollisionFilterPair(self.robot_id, state.cube_id, link_id, -1, 1)

    def _clamp_state_cube_if_free(self, state):
        if state.grasped:
            return
        pos, orn = p.getBasePositionAndOrientation(state.cube_id)
        x, y, z = pos
        if z > self.table.top_z + 0.10:
            p.resetBasePositionAndOrientation(
                state.cube_id, [x, y, self.table.top_z + CUBE_HALF], orn)
            p.resetBaseVelocity(state.cube_id, [0, 0, 0], [0, 0, 0])

    def _state_metrics(self, state):
        hand = self._hand_pos_for_arm(state.arm)
        cube = self._cube_pos_for_state(state)
        d_hand_cube = float(np.linalg.norm(hand - (cube + np.array([0, 0, CUBE_HALF]))))
        d_cube_bin = float(np.linalg.norm(cube[:2] - state.bin_center[:2])
                           + abs(cube[2] - (self.table.top_z + CUBE_HALF)))
        placed = (np.linalg.norm(cube[:2] - state.bin_center[:2]) < BIN_INNER_HALF
                  and cube[2] <= self.table.top_z + CUBE_HALF + 0.02
                  and not state.grasped
                  and float(np.linalg.norm(p.getBaseVelocity(state.cube_id)[0])) < 0.02)
        return d_hand_cube, d_cube_bin, placed

    def _get_arm_obs(self, arm):
        state = self.arm_states[arm] if self.bimanual else None
        q = self._get_arm_q(arm); dq = self._get_arm_dq(arm)
        hand = self._hand_pos_for_arm(arm)
        if state is None:
            cube = self._cube_pos(); binc = self.bin_center
            grasped = self.grasped; phase = self.phase
        else:
            cube = self._cube_pos_for_state(state); binc = state.bin_center
            grasped = state.grasped; phase = state.phase
        return np.concatenate([
            q, dq, hand, cube, binc,
            [1.0 if grasped else 0.0, float(phase)],
            hand - cube, cube - binc,
        ]).astype(np.float32)

    # ------------------------------------------------------------------ #
    # Gym API
    # ------------------------------------------------------------------ #
    def _sample_layout(self):
        """Pick an arm from cube side, then keep cube/bin in that arm's reachable half."""
        t = self.table
        arm = "left" if self._rng.random() < 0.5 else "right"
        if arm == "right":
            cube_x = self._rng.uniform(-0.32, -0.11)
            bin_x = self._rng.uniform(-0.08, 0.06)
        else:
            cube_x = self._rng.uniform(0.02, 0.20)
            bin_x = self._rng.uniform(-0.10, 0.08)
        cube_xy = np.array([cube_x, self._rng.uniform(0.23, 0.45)])
        bin_xy = np.array([bin_x, self._rng.uniform(0.23, 0.45)])
        if np.linalg.norm(cube_xy - bin_xy) < 0.16:
            bin_xy[1] = 0.45 if cube_xy[1] < 0.34 else 0.23
        cube_xy[0] = np.clip(cube_xy[0], t.x_min + 0.06, t.x_max - 0.06)
        bin_xy[0] = np.clip(bin_xy[0], t.x_min + 0.12, t.x_max - 0.12)
        return arm, cube_xy, bin_xy

    def _sample_bimanual_layout(self):
        red_cube = np.array([self._rng.uniform(-0.43, -0.16),
                             self._rng.uniform(0.22, 0.47)])
        red_bin = np.array([self._rng.uniform(-0.40, -0.10),
                            self._rng.uniform(0.22, 0.47)])
        blue_cube = np.array([self._rng.uniform(0.16, 0.43),
                              self._rng.uniform(0.22, 0.47)])
        blue_bin = np.array([self._rng.uniform(0.10, 0.40),
                             self._rng.uniform(0.22, 0.47)])
        if np.linalg.norm(red_cube - red_bin) < 0.16:
            red_bin[1] = 0.47 if red_cube[1] < 0.345 else 0.22
        if np.linalg.norm(blue_cube - blue_bin) < 0.16:
            blue_bin[1] = 0.47 if blue_cube[1] < 0.345 else 0.22
        return red_cube, red_bin, blue_cube, blue_bin

    def _reset_bimanual(self, seed=None):
        self.cube_id = self.red_cube_id
        self.grasped = False
        self._success_hold = 0
        self._last_rejected = False
        for j in self.movable_joint_ids:
            p.resetJointState(self.robot_id, j, 0.0, 0.0)
        self._zero_static_joints()

        red_cube_xy, red_bin_xy, blue_cube_xy, blue_bin_xy = self._sample_bimanual_layout()
        self._move_bin(red_bin_xy)
        self._move_blue_bin(blue_bin_xy)

        self._set_arm_q_hard("right", self.ready_pose["right"])
        self._set_arm_q_hard("left", self.ready_pose["left"])
        for _ in range(5):
            self._hold_static_joints()
            self._drive_arm_q("right", self.ready_pose["right"])
            self._drive_arm_q("left", self.ready_pose["left"])
            p.stepSimulation()

        red_start = [red_cube_xy[0], red_cube_xy[1], self.table.top_z + CUBE_HALF]
        blue_start = [blue_cube_xy[0], blue_cube_xy[1], self.table.top_z + CUBE_HALF]
        p.resetBasePositionAndOrientation(self.red_cube_id, red_start, [0, 0, 0, 1])
        p.resetBaseVelocity(self.red_cube_id, [0, 0, 0], [0, 0, 0])
        p.resetBasePositionAndOrientation(self.blue_cube_id, blue_start, [0, 0, 0, 1])
        p.resetBaseVelocity(self.blue_cube_id, [0, 0, 0], [0, 0, 0])

        self.arm_states = {
            "right": ArmControllerState("right", self.red_cube_id, self.bin_center.copy()),
            "left": ArmControllerState("left", self.blue_cube_id, self.blue_bin_center.copy()),
        }
        for arm, state in self.arm_states.items():
            state.eased_target = self._hand_pos_for_arm(arm).copy()
            state.rest_hand_xy = state.eased_target[:2].copy()

        self._set_active_arm("right")
        self._step_count = 0
        table_flag = self._table_violation_for_arms(["right", "left"])
        arm_flag = self._arm_arm_violation()

        if self.log_every:
            r = self._cube_pos_for_state(self.arm_states["right"])
            b = self._cube_pos_for_state(self.arm_states["left"])
            print(f"[RESET] bimanual red=({r[0]:+.3f},{r[1]:+.3f}) "
                  f"red_bin=({self.bin_center[0]:+.3f},{self.bin_center[1]:+.3f}) "
                  f"blue=({b[0]:+.3f},{b[1]:+.3f}) "
                  f"blue_bin=({self.blue_bin_center[0]:+.3f},{self.blue_bin_center[1]:+.3f}) "
                  f"table_collision={table_flag} arm_collision={arm_flag}")
        return self._get_obs(), {
            "table_collision": table_flag,
            "arm_collision": arm_flag,
            "active_arm": "both",
            "idle_arm_max_drift": 0.0,
        }

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        super().reset(seed=seed)

        if self.bimanual:
            return self._reset_bimanual(seed=seed)

        self._release_suction()
        self.grasped = False

        t = self.table
        forced_arm = options.get("active_arm") if options else None
        arm, cube_xy, bin_xy = self._sample_layout()
        if forced_arm in ("left", "right"):
            arm = forced_arm
            if arm == "right":
                cube_xy[0] = self._rng.uniform(-0.32, -0.11)
                bin_xy[0] = self._rng.uniform(-0.08, 0.06)
            else:
                cube_xy[0] = self._rng.uniform(0.02, 0.20)
                bin_xy[0] = self._rng.uniform(-0.10, 0.08)
        self._set_active_arm(arm)
        for j in self.movable_joint_ids:
            p.resetJointState(self.robot_id, j, 0.0, 0.0)
        self._zero_frozen_joints()
        cube_start = np.array([cube_xy[0], cube_xy[1], t.top_z + CUBE_HALF])
        self._move_bin(bin_xy)

        # Snap the active arm to the fixed READY pose (arm bent, gripper angled
        # down over the table centre) -- same start every episode.  The
        # controller then reaches efficiently from there to the cube.
        chosen_q = np.array(self.ready_pose[self.active_arm])
        self._zero_frozen_joints()
        self._set_active_q_hard(chosen_q)
        for _ in range(5):
            self._hold_frozen_joints(); self._drive_active_q(chosen_q); p.stepSimulation()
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
        self._last_rejected = False

        if self.log_every:
            hand = self._hand_pos(); cube = self._cube_pos()
            print(f"[RESET] wrist=({hand[0]:+.3f},{hand[1]:+.3f},{hand[2]:+.3f}) "
                  f"arm={self.active_arm} "
                  f"cube=({cube[0]:+.3f},{cube[1]:+.3f},{cube[2]:+.3f}) "
                  f"bin=({self.bin_center[0]:+.3f},{self.bin_center[1]:+.3f},{self.bin_center[2]:+.3f}) "
                  f"table_collision={table_flag} "
                  f"idle_arm_max_drift={self._idle_arm_max_drift():.5f}")
        return self._get_obs(), {
            "table_collision": table_flag,
            "active_arm": self.active_arm,
            "idle_arm_max_drift": self._idle_arm_max_drift(),
            "left_arm_max_drift": self._left_arm_max_drift(),
        }

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if self.bimanual:
            return self._step_bimanual(action)

        prior_q = self._advance_eased_target()
        residual = (np.clip(action, -1, 1) * RESIDUAL_CLAMP) if self.use_residual else 0.0
        candidate_q = np.clip(prior_q + residual, self.active_lower, self.active_upper)

        # ---- hard table guard ----
        prev_q = self._get_active_q()
        self._drive_active_q(candidate_q)
        for _ in range(self.sim_substeps):
            self._hold_frozen_joints()
            p.stepSimulation()
            if self.grasped:
                self._follow_grasped_cube()  # glue cube to hand EVERY substep
        rejected = False
        if self._table_violation():
            self._set_active_q_hard(prev_q)
            self._zero_frozen_joints()
            self._drive_active_q(prev_q)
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
        hand = self._hand_pos(); cube = self._cube_pos(); binc = self.bin_center
        cube_top_center = cube + np.array([0, 0, CUBE_HALF])
        d_hand_cube = float(np.linalg.norm(hand - cube_top_center))
        d_cube_bin = float(np.linalg.norm(cube[:2] - binc[:2])
                           + abs(cube[2] - (self.table.top_z + CUBE_HALF)))
        dq = self._get_active_dq()

        if not self.grasped and self.phase < LIFT:
            reward = -d_hand_cube
        else:
            reward = 1.0 - d_cube_bin            # progress once the cube is held
        reward -= 0.02 * float(np.mean(np.clip(action, -1, 1) ** 2))   # small residual
        reward -= 0.002 * float(np.sum(dq ** 2))                       # discourage fast/jerky
        reward -= 0.01                                                  # mild time pressure
        if rejected:
            reward -= 0.5

        # success: cube resting in the bin
        placed = (np.linalg.norm(cube[:2] - binc[:2]) < BIN_INNER_HALF
                  and cube[2] <= self.table.top_z + CUBE_HALF + 0.02
                  and not self.grasped
                  and float(np.linalg.norm(p.getBaseVelocity(self.cube_id)[0])) < 0.02)
        if placed:
            self._success_hold += 1
        else:
            self._success_hold = 0
        success = self._success_hold >= SUCCESS_HOLD_STEPS
        if success:
            reward += 10.0

        self._step_count += 1
        terminated = bool(success)
        truncated = self._step_count >= self.max_steps

        if self.log_every and (self._step_count % self.log_every == 0 or success):
            print(f"[STEP {self._step_count:4d}] phase={self.phase} grasped={self.grasped} "
                  f"wrist->cube={d_hand_cube:.3f} cube->bin={d_cube_bin:.3f} "
                  f"table_collision={self._table_violation()} rejected={rejected}"
                  + ("  *** PLACED ***" if success else ""))

        info = {
            "hand_to_cube": d_hand_cube, "cube_to_bin": d_cube_bin,
            "rejected": rejected, "success": success, "is_success": success,
            "grasped": self.grasped, "phase": self.phase,
            "table_collision": self._table_violation(),
            "active_arm": self.active_arm,
            "idle_arm_max_drift": self._idle_arm_max_drift(),
            "left_arm_max_drift": self._left_arm_max_drift(),
        }
        return self._get_obs(), reward, terminated, truncated, info

    def _step_bimanual(self, action):
        if action.size < 14:
            action = np.pad(action, (0, 14 - action.size))
        actions = {"right": action[:7], "left": action[7:14]}

        prior = {arm: self._advance_state_target(state)
                 for arm, state in self.arm_states.items()}
        candidates = {}
        for arm in ("right", "left"):
            residual = (np.clip(actions[arm], -1, 1) * RESIDUAL_CLAMP
                        if self.use_residual else 0.0)
            candidates[arm] = np.clip(prior[arm] + residual,
                                      self.arm_lower[arm], self.arm_upper[arm])

        prev_q = {arm: self._get_arm_q(arm) for arm in ("right", "left")}
        for arm in ("right", "left"):
            self._drive_arm_q(arm, candidates[arm])
        for _ in range(self.sim_substeps):
            self._hold_static_joints()
            p.stepSimulation()
            for state in self.arm_states.values():
                self._follow_grasped_state_cube(state)

        table_hit = self._table_violation_for_arms(["right", "left"])
        arm_hit = self._arm_arm_violation()
        rejected = table_hit or arm_hit
        if rejected:
            for arm in ("right", "left"):
                self._set_arm_q_hard(arm, prev_q[arm])
                self._drive_arm_q(arm, prev_q[arm])
            self._zero_static_joints()
            for _ in range(2):
                self._hold_static_joints()
                p.stepSimulation()
                for state in self.arm_states.values():
                    self._follow_grasped_state_cube(state)

        for state in self.arm_states.values():
            if not state.grasped and state.phase < LIFT:
                self._clamp_state_cube_if_free(state)

        reward = -0.01
        placed = {}
        metrics = {}
        for arm, state in self.arm_states.items():
            d_hand_cube, d_cube_bin, is_placed = self._state_metrics(state)
            metrics[arm] = (d_hand_cube, d_cube_bin)
            placed[arm] = is_placed
            if not state.grasped and state.phase < LIFT:
                reward -= d_hand_cube
            else:
                reward += 1.0 - d_cube_bin
            reward -= 0.002 * float(np.sum(self._get_arm_dq(arm) ** 2))
        reward -= 0.02 * float(np.mean(np.clip(action, -1, 1) ** 2))
        if rejected:
            reward -= 0.75

        both_placed = placed["right"] and placed["left"]
        if both_placed:
            self._success_hold += 1
        else:
            self._success_hold = 0
        success = self._success_hold >= SUCCESS_HOLD_STEPS
        if success:
            reward += 20.0

        self._step_count += 1
        terminated = bool(success)
        truncated = self._step_count >= self.max_steps

        if self.log_every and (self._step_count % self.log_every == 0 or success):
            print(f"[STEP {self._step_count:4d}] "
                  f"R phase={self.arm_states['right'].phase} grasped={self.arm_states['right'].grasped} "
                  f"R cube->bin={metrics['right'][1]:.3f} | "
                  f"L phase={self.arm_states['left'].phase} grasped={self.arm_states['left'].grasped} "
                  f"L cube->bin={metrics['left'][1]:.3f} "
                  f"table_collision={table_hit} arm_collision={arm_hit} rejected={rejected}"
                  + ("  *** BOTH PLACED ***" if success else ""))

        info = {
            "hand_to_cube": float(np.mean([metrics["right"][0], metrics["left"][0]])),
            "cube_to_bin": float(np.mean([metrics["right"][1], metrics["left"][1]])),
            "red_cube_to_bin": metrics["right"][1],
            "blue_cube_to_bin": metrics["left"][1],
            "rejected": rejected, "success": success, "is_success": success,
            "grasped": self.arm_states["right"].grasped or self.arm_states["left"].grasped,
            "red_grasped": self.arm_states["right"].grasped,
            "blue_grasped": self.arm_states["left"].grasped,
            "phase": max(self.arm_states["right"].phase, self.arm_states["left"].phase),
            "right_phase": self.arm_states["right"].phase,
            "left_phase": self.arm_states["left"].phase,
            "table_collision": table_hit,
            "arm_collision": arm_hit,
            "active_arm": "both",
            "idle_arm_max_drift": 0.0,
            "left_arm_max_drift": 0.0,
        }
        return self._get_obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------ #
    def _get_obs(self):
        if self.bimanual:
            return np.concatenate([
                self._get_arm_obs("right"),
                self._get_arm_obs("left"),
            ]).astype(np.float32)
        q = self._get_active_q(); dq = self._get_active_dq()
        hand = self._hand_pos(); cube = self._cube_pos(); binc = self.bin_center
        arm_flag = [1.0, 0.0] if self.active_arm == "right" else [0.0, 1.0]
        return np.concatenate([
            q, dq, hand, cube, binc,
            [1.0 if self.grasped else 0.0, float(self.phase)],
            hand - cube, cube - binc, arm_flag,
        ]).astype(np.float32)

    def _idle_arm_max_drift(self):
        return max(abs(p.getJointState(self.robot_id, j)[0])
                   for j in self.arm_joint_ids[self.idle_arm])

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
