"""UR5e grasp planner. The student entry point is api.plan_grasp.

Call api.plan_grasp(position_base, rotation_base_tcp) with a pinch point in metres
and a 3x3 TCP rotation, both in the arm base frame. TCP +Z points along the approach.
Check plan.ok before using plan.pregrasp, plan.position and plan.lift. On failure,
plan.reason identifies the rejected input or unreachable part of the motion.
Planning checks arm reachability and does not advance the simulation.
"""
from dataclasses import dataclass
from threading import local

import mujoco
import numpy as np
import torch

import api
from . import scene


@dataclass
class Plan:
    """Result of planning.  If ok is False, reason says why (api.PLAN_REASONS) and the arm does not move."""
    ok: bool
    reason: str
    position: torch.Tensor = None        # (3,)  TCP grasp point
    rotation: torch.Tensor = None        # (3, 3) TCP orientation
    approach: torch.Tensor = None        # (3,)  approach direction (third column of rotation)
    pregrasp: torch.Tensor = None        # (3,)  pre-grasp point; from here along approach to position
    lift: torch.Tensor = None            # (3,)  where the TCP is lifted to after closing
    joints: torch.Tensor = None          # (3, 6) joint angles at pre-grasp, grasp and lift
    opening: float = api.APPROACH_OPENING
    transit: torch.Tensor = None        # optional high waypoint vertically above the start of an oblique approach


def plan_grasp(position_base, rotation_base_tcp, arm=None, start_joints=None, entry_height=None):
    """Build the pre-grasp point, the straight approach and the lift point from the caller's grasp point
    and pose, and check that the arm can reach them.

    The approach direction is the third column of rotation_base_tcp (TCP +Z).  The planner never
    changes the position or pose it is given.
    """
    def tensor(value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
        return torch.as_tensor(value, dtype=torch.float32)

    position, rotation = tensor(position_base), tensor(rotation_base_tcp)
    if position.shape != (3,) or not torch.isfinite(position).all():
        return Plan(False, "invalid_position")
    if rotation.shape != (3, 3) or not torch.isfinite(rotation).all() or (
            (rotation.T @ rotation - torch.eye(3)).abs().max() > 1e-3) or torch.linalg.det(rotation) < 0:
        return Plan(False, "invalid_rotation")
    if arm is None:
        arm, start_joints = _planning_arm()
    approach = rotation[:, 2].clone()
    distance = api.APPROACH_DISTANCE
    if approach[2] < -0.5:               # coming from above: start clear of the whole mound
        height = api.SAFE_HEIGHT if entry_height is None else entry_height
        distance = max(distance, float((height - position[2]) / -approach[2]))
    pregrasp = position - approach * distance
    lift = position.clone()
    lift[2] = max(api.SAFE_HEIGHT, float(position[2]) + LIFT_HEIGHT)
    plan = Plan(False, "ok", position.clone(), rotation.clone(), approach, pregrasp, lift)
    joints, solved = start_joints[None], []
    start_position, start_rotation, _ = arm.forward(joints)
    start_pose = start_position[0], start_rotation[0]
    if entry_height is not None and pregrasp[2] < api.SAFE_HEIGHT:
        plan.transit = pregrasp.clone()
        plan.transit[2] = api.SAFE_HEIGHT
        joints, reached = _along_line(arm, joints, start_pose, (plan.transit, rotation), 20)
        if not reached:
            plan.reason = "unreachable_pregrasp"
            return plan
        start_pose = plan.transit, rotation
    legs = (("unreachable_pregrasp", start_pose, (pregrasp, rotation), 20),
            ("unreachable_grasp", (pregrasp, rotation), (position, rotation), 10),
            ("unreachable_lift", (position, rotation), (lift, rotation), 8))
    for reason, start, goal, steps in legs:
        joints, reached = _along_line(arm, joints, start, goal, steps)
        if not reached or goal[0][2] < 0.0:      # below the table counts as out of reach
            plan.reason = reason
            return plan
        solved.append(joints[0])
    plan.ok, plan.joints = True, torch.stack(solved)
    return plan


HOME_POSITION = (0.24, -0.34, 0.36)      # pinch point at rest: out of the camera's view of the pile
HOME_ROTATION = ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))      # pointing straight down
ELBOW_RANGE = (0.2, 3.1)                 # the elbow stays bent upwards; it may never flip
LIFT_HEIGHT = 0.10                       # the lift goes up at least this far
REACHED_DISTANCE, REACHED_ANGLE = 0.003, 0.05      # how exactly the planner must reach a pose (m, rad)


_cached = None


def _planning_arm():
    global _cached
    if _cached is None:
        arm = build_arm(scene.build_model())
        _cached = arm, resting_joints(arm)
    return _cached


def _along_line(arm, joints, start, goal, steps):
    """Move the pinch pose in a straight line; returns the final joints and whether the goal was reached."""
    (p0, r0), (p1, r1) = start, goal
    turn = rotation_vector((r1 @ r0.T)[None])[0]
    angle, axis = turn.norm(), normalize(turn)
    for k in range(1, steps + 1):
        s = k / steps
        matrix = axis_angle_matrix(axis[None], (s * angle).reshape(1))[0] @ r0
        joints = arm.solve(joints, (p0 + s * (p1 - p0))[None], matrix[None], iterations=3, step=0.2)
    joints = arm.solve(joints, p1[None], r1[None], iterations=15, step=0.2)
    position, rotation, _ = arm.forward(joints)
    reached = (position[0] - p1).norm() < REACHED_DISTANCE and (
        rotation_vector((r1 @ rotation[0].T)[None]).norm() < REACHED_ANGLE)
    return joints, bool(reached)


# ==================================================================================================
# Rotations and kinematics
# ==================================================================================================
def normalize(v, eps=1e-9):
    return v / v.norm(dim=-1, keepdim=True).clamp(min=eps)


def quat_to_matrix(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=-1).view(*q.shape[:-1], 3, 3)


def matrix_to_quat(m):
    """Unit quaternion (w, x, y, z); picks the numerically largest component first."""
    m00, m11, m22 = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    candidates = torch.stack([
        torch.stack([1 + m00 + m11 + m22, m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0],
                     m[..., 1, 0] - m[..., 0, 1]], -1),
        torch.stack([m[..., 2, 1] - m[..., 1, 2], 1 + m00 - m11 - m22, m[..., 0, 1] + m[..., 1, 0],
                     m[..., 0, 2] + m[..., 2, 0]], -1),
        torch.stack([m[..., 0, 2] - m[..., 2, 0], m[..., 0, 1] + m[..., 1, 0], 1 - m00 + m11 - m22,
                     m[..., 1, 2] + m[..., 2, 1]], -1),
        torch.stack([m[..., 1, 0] - m[..., 0, 1], m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1],
                     1 - m00 - m11 + m22], -1)], dim=-2)
    best = torch.diagonal(candidates, dim1=-2, dim2=-1).argmax(dim=-1)
    chosen = torch.gather(candidates, -2, best[..., None, None].expand(*best.shape, 1, 4)).squeeze(-2)
    q = normalize(chosen)
    return torch.where(q[..., :1] < 0, -q, q)


def rotation_vector(m):
    """Axis times angle of a rotation matrix."""
    q = matrix_to_quat(m)
    sine = q[..., 1:].norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(sine, q[..., :1])
    return q[..., 1:] * torch.where(sine > 1e-7, angle / sine.clamp(min=1e-7), torch.full_like(sine, 2.0))


def axis_angle_matrix(axis, angle):
    """Rotation about a unit axis (..., 3) by angle (...)."""
    x, y, z = axis.unbind(-1)
    c, s = torch.cos(angle), torch.sin(angle)
    t = 1 - c
    return torch.stack([t * x * x + c, t * x * y - s * z, t * x * z + s * y,
                        t * x * y + s * z, t * y * y + c, t * y * z - s * x,
                        t * x * z - s * y, t * y * z + s * x, t * z * z + c], -1).view(*angle.shape, 3, 3)


class Arm:
    """Forward kinematics and damped inverse kinematics of the UR5e up to the gripper pinch point."""

    def __init__(self, mjm, joint_names, site_name):
        self.model = mjm
        self.site = mjm.site(site_name).id
        joints = [mjm.joint(name).id for name in joint_names]
        self.qpos_indices = mjm.jnt_qposadr[joints]
        self.dofs = mjm.jnt_dofadr[joints]
        self.limits = torch.as_tensor(mjm.jnt_range[joints], dtype=torch.float32)
        self.eye = torch.eye(6)
        self.scratch = local()  # the public planner can also be called from separate threads

    def forward(self, q):
        """TCP pose and arm Jacobian at each trial configuration, independent of live physics."""
        if not hasattr(self.scratch, "data"):
            self.scratch.data = mujoco.MjData(self.model)
        data = self.scratch.data
        positions = np.empty((len(q), 3), dtype=np.float32)
        rotations = np.empty((len(q), 3, 3), dtype=np.float32)
        jacobians = np.empty((len(q), 6, 6), dtype=np.float32)
        jac = np.empty((6, self.model.nv))
        for i, joints in enumerate(q.detach().numpy()):
            data.qpos[self.qpos_indices] = joints
            mujoco.mj_kinematics(self.model, data)
            mujoco.mj_comPos(self.model, data)
            mujoco.mj_jacSite(self.model, data, jac[:3], jac[3:], self.site)
            positions[i] = data.site_xpos[self.site]
            rotations[i] = data.site_xmat[self.site].reshape(3, 3)
            jacobians[i] = jac[:, self.dofs]
        return torch.from_numpy(positions), torch.from_numpy(rotations), torch.from_numpy(jacobians)

    def solve(self, q, position, rotation, iterations=3, step=0.09, weight=0.45, damping=0.0008):
        """Move joints toward a pinch pose with a few damped least-squares iterations."""
        for _ in range(iterations):
            p, r, jacobian = self.forward(q)
            turn = 0.5 * torch.cross(r.transpose(1, 2), rotation.transpose(1, 2), dim=-1).sum(dim=1)
            error = torch.cat([position - p, weight * turn], dim=-1)
            scale = torch.cat([torch.ones(3, device=q.device), torch.full((3,), weight, device=q.device)])
            j = jacobian * scale[None, :, None]
            delta = j.transpose(1, 2) @ torch.linalg.solve(j @ j.transpose(1, 2) + damping * self.eye, error[..., None])
            q = torch.clamp(q + delta.squeeze(-1).clamp(-step, step), self.limits[:, 0], self.limits[:, 1])
        return q


def build_arm(model):
    arm = Arm(model, scene.ARM_JOINTS, "tcp")
    arm.limits[2] = torch.tensor(ELBOW_RANGE)
    return arm


def resting_joints(arm):
    """Joint angles of the resting pose."""
    position = torch.tensor(HOME_POSITION)[None]
    rotation = torch.tensor(HOME_ROTATION)[None]
    joints = torch.tensor([[-2.7, -1.6, 1.7, -1.65, -1.57, 0.]])
    return arm.solve(joints, position, rotation, iterations=60, step=0.2)[0]
