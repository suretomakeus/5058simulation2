"""Scene and simulation: workcell, robot model, cube mound and many scenes simulated in parallel.

Lengths are metres in the world frame; the table top is z = 0.
"""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

import mujoco
import numpy as np
import torch
import api


# ==================================================================================================
# Workcell, robot and cubes
# ==================================================================================================
ASSETS = Path(__file__).resolve().parents[1] / "assets"
ARM_JOINTS = tuple(f"ur_{n}_joint" for n in
                   ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"))
TIMESTEP = 0.004

# Each pocket surrounds a small cube with four side posts supporting a lid and two upper covers.
# The red cube is the small cube of one pocket, drawn at random for every scene.
POCKETS = 5
SMALL, POST, LID = 0.0105, 0.0130, 0.0270      # half edge lengths of the pocket cubes
CUBES = api.CUBES
UPPER_COVERS = 2 * POCKETS
LOOSE_CUBES = CUBES - 6 * POCKETS - UPPER_COVERS
# The last size pool supplies both upper covers and free-falling cubes.
CUBE_HALF = np.concatenate([np.full(POCKETS, SMALL), np.full(4 * POCKETS, POST), np.full(POCKETS, LID),
                            np.random.default_rng(0).permutation(np.linspace(0.012, 0.019, UPPER_COVERS + LOOSE_CUBES))])
DENSITY = 560.0
GREEN = (0.13, 0.58, 0.28, 1.0)
RED = (0.88, 0.055, 0.05, 1.0)

HEAP = np.array(api.MOUND_CENTRE)    # centre of the mound
TRAY = np.array(api.TRAY_CENTRE)     # where the red cube must end up
TRAY_HALF = np.array(api.TRAY_HALF)
TRAY_FLOOR = api.TRAY_FLOOR

CAMERA = np.array(api.CAMERA_POSITION)   # fixed overhead camera, looking straight down
CAMERA_FOVY = api.CAMERA_FOVY
CAMERA_SIZE = (api.IMAGE_HEIGHT, api.IMAGE_WIDTH)


def _robot_part(folder, filename):
    """Load the component MJCF and enable gravity compensation on its moving bodies."""
    spec = mujoco.MjSpec.from_file(str(ASSETS / folder / filename))
    for body in spec.bodies:
        if body != spec.worldbody:
            body.gravcomp = 1
    return spec


def build_model():
    spec = mujoco.MjSpec.from_file(str(ASSETS / "workcell.xml"))
    spec.option.timestep = TIMESTEP
    world = spec.worldbody
    box = mujoco.mjtGeom.mjGEOM_BOX
    for number, (px, py) in enumerate(api.PLACE_SLOTS.tolist()):
        world.add_geom(name=f"place{number}", type=box, pos=[px, py, .0002], size=[.025, .025, .0002],
                       rgba=[.30, .35, .35, 1], contype=0, conaffinity=0)
    (x, y), (w, h) = TRAY, TRAY_HALF + .002
    tray = dict(type=box, rgba=[.13, .60, .66, 1])
    world.add_geom(name="tray", pos=[x, y, TRAY_FLOOR / 2], size=[w, h, TRAY_FLOOR / 2], **tray)
    for i, sign in enumerate((-1, 1)):
        world.add_geom(name=f"tray_x{i}", pos=[x + sign*w, y, .009], size=[.002, h, .007], **tray)
        world.add_geom(name=f"tray_y{i}", pos=[x, y + sign*h, .009], size=[w, .002, .007], **tray)
    world.add_camera(name="overhead", pos=CAMERA, fovy=CAMERA_FOVY)

    arm = _robot_part("universal_robots_ur5e", "ur5e.xml")
    for key in list(arm.keys):
        arm.delete(key)  # standalone UR5e demonstration keyframe
    spec.attach(arm, frame=world.add_frame(pos=[0, 0, .008]), prefix="ur_")
    site = spec.site("ur_attachment_site")
    flange = spec.body("ur_wrist_3_link").add_body(name="tool_flange", pos=site.pos, quat=site.quat, gravcomp=1)
    gripper = _robot_part("robotiq_2f85", "2f85.xml")
    spec.attach(gripper, frame=flange.add_frame(), prefix="rq_")
    tcp = spec.site("rq_pinch")
    tcp.name, tcp.rgba = "tcp", [0, 0, 0, 0]
    for body in ("rq_base_mount", "rq_base"):
        spec.add_exclude(bodyname1="ur_wrist_3_link", bodyname2=body)
    for index, half in enumerate(CUBE_HALF):
        name = f"cube{index}"
        body = world.add_body(name=name, pos=[2 + .1*(index % 9), 2 + .1*(index // 9), .5])
        body.add_freejoint(name=name)
        body.add_geom(name=name, type=box, size=[half]*3, mass=DENSITY*(2*half)**3, rgba=GREEN)
    return spec.compile()


# ==================================================================================================
# Mound: cubes fall in groups from above, later groups closer to the middle
# ==================================================================================================
COVER_LAYERS = 3
GROUPS = (6 * POCKETS + UPPER_COVERS, 12, 11, 10, 9, 9)  # assembled pockets, then free-fall batches
RADII = (0.17, 0.165, 0.16, 0.15, 0.14)
SPACING = 0.050                  # centres at least this far apart in one group, so none overlap
POST_OFFSET = 0.0275             # 4 mm between a target face and the facing support block
POCKET_RING = 0.105              # one pocket in the middle, the others on a ring of this radius
assert sum(GROUPS) == CUBES


def _cube_quaternion(yaw, roll=0.0, pitch=0.0):
    """Return a MuJoCo (w, x, y, z) quaternion for fixed-axis roll, pitch and yaw."""
    quat = np.empty(4)
    mujoco.mju_euler2Quat(quat, [roll, pitch, yaw], "XYZ")
    return quat


def release_plan(rng):
    """Where every cube starts: poses (CUBES, 7) and the group number (CUBES,).

    Group 0 (the pockets) is set down exactly at the given height; the height of the other
    groups is decided when they are released above the pile.
    """
    poses = np.zeros((CUBES, 7), np.float32)
    group = np.zeros(CUBES, np.int64)
    turn = rng.uniform(-np.pi, np.pi)
    middle = HEAP + rng.uniform(-0.014, 0.014, 2)
    centres = [middle]
    for k in range(POCKETS - 1):
        angle = turn + 2 * np.pi * k / (POCKETS - 1)
        centres.append(middle + POCKET_RING * np.array([np.cos(angle), np.sin(angle)]) + rng.uniform(-0.006, 0.006, 2))
    by_size = np.argsort(CUBE_HALF[6 * POCKETS:]) + 6 * POCKETS
    middle_covers = rng.permutation(by_size[-POCKETS:])
    top_covers = rng.permutation(by_size[-UPPER_COVERS:-POCKETS])
    for pocket, centre in zip(rng.permutation(POCKETS), centres):
        yaw = rng.uniform(-np.pi, np.pi)
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        poses[pocket] = [*centre, SMALL + 0.0003, *_cube_quaternion(yaw + rng.uniform(-0.07, 0.07))]
        for number, side in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1))):
            xy = centre + rotation @ (POST_OFFSET * np.array(side))
            poses[POCKETS + 4 * pocket + number] = [*xy, POST + 0.0003, *_cube_quaternion(yaw)]
        poses[5 * POCKETS + pocket] = [*centre, 2 * POST + LID + 0.0006, *_cube_quaternion(yaw + rng.uniform(-0.1, 0.1))]
        top = 2 * POST + 2 * LID + 0.0006
        for cube in (middle_covers[pocket], top_covers[pocket]):
            z = top + CUBE_HALF[cube] + 0.0002
            # Put the covers on the line of sight, including the parallax of outside pockets.
            xy = centre + (CAMERA[:2] - centre) * ((z - SMALL) / (CAMERA[2] - SMALL))
            poses[cube] = [*(xy + rng.uniform(-0.0015, 0.0015, 2)), z, *_cube_quaternion(rng.uniform(-np.pi, np.pi))]
            top = z + CUBE_HALF[cube]
    loose = rng.permutation(by_size[:-UPPER_COVERS])
    taken = 0
    for number, (size, radius) in enumerate(zip(GROUPS[1:], RADII), start=1):
        points = []
        spacing = SPACING
        while len(points) < size:
            for _ in range(60):
                reach = radius * np.sqrt(rng.random())
                angle = rng.uniform(0, 2 * np.pi)
                point = reach * np.array([np.cos(angle), np.sin(angle)])
                if (min(np.linalg.norm(HEAP + point - c) for c in centres) > 0.047
                        and all(np.linalg.norm(point - p) >= spacing for p in points)):
                    points.append(point)
                    break
            else:
                spacing *= 0.93           # too crowded: allow the group to sit a little closer
        for cube, point in zip(loose[taken:taken + size], points):
            # A free turn about the vertical and a modest tilt; falling does the rest.
            yaw, roll, pitch = rng.uniform(-np.pi, np.pi), *rng.uniform(-0.3, 0.3, 2)
            poses[cube] = [*(HEAP + point), 0.0, *_cube_quaternion(yaw, roll, pitch)]
            group[cube] = number
        taken += size
    return poses, group


def cover_depth(centres, axes, target):
    """Minimum number of distinct nearer cubes on any pixel ray hitting the target.

    Private scene-generation check on the settled pile and calibrated overhead camera.
    """
    focal = float(api.CAMERA_K[0, 0])
    cx, cy = api.CAMERA_K[:2, 2].tolist()
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    corners = centres[target] + CUBE_HALF[target] * corners @ axes[target].T - CAMERA
    screen = corners[:, :2] / -corners[:, 2:] * [focal, -focal] + [cx, cy]
    low = np.maximum(0, np.floor(screen.min(axis=0)).astype(int))
    high = np.minimum(CAMERA_SIZE[::-1], np.ceil(screen.max(axis=0)).astype(int) + 1)
    u, v = np.meshgrid(np.arange(low[0], high[0]), np.arange(low[1], high[1]))
    rays = np.stack(((u.ravel()-cx)/focal, (cy-v.ravel())/focal, -np.ones(u.size)), axis=1)
    origin = np.einsum("bi,bij->bj", CAMERA-centres, axes)[:, None]
    direction = np.einsum("pi,bij->bpj", rays, axes)
    direction = np.where(abs(direction) < 1e-12, 1e-12, direction)
    side_a = (-CUBE_HALF[:, None, None] - origin) / direction
    side_b = (CUBE_HALF[:, None, None] - origin) / direction
    entry = np.minimum(side_a, side_b).max(axis=2)
    leave = np.maximum(side_a, side_b).min(axis=2)
    hit = (entry <= leave) & (leave > 0)
    layers = ((entry < entry[target]) & hit).sum(axis=0)[hit[target]]
    return int(layers.min()) if layers.size else 0


# ==================================================================================================
# Parallel simulation: every state is a tensor whose first dimension is the scene
# ==================================================================================================
class Simulation:
    """Many copies of the workcell, stepped together; one row per copy ("world") in every tensor.

    MuJoCo steps an independent MjData per world; colours are applied only to display scenes.
    """

    def __init__(self, num_envs):
        self.num_envs = num_envs
        self.model = mjm = build_model()
        self.world_data = [mujoco.MjData(mjm) for _ in range(num_envs)]
        zeros = lambda *shape: torch.zeros((num_envs, *shape), dtype=torch.float32)
        self.qpos = torch.as_tensor(mjm.qpos0, dtype=torch.float32).repeat(num_envs, 1)
        self.qvel, self.ctrl = zeros(mjm.nv), zeros(mjm.nu)
        self.tcp, self.tcp_matrix = zeros(3), zeros(3, 3)
        self.pad_centres, self.pad_matrices = zeros(4, 3), zeros(4, 3, 3)
        self.contacts_by_world = [None] * num_envs
        self.pool = ThreadPoolExecutor(max_workers=min(num_envs, os.cpu_count() or 1))
        self.geom_rgba = torch.from_numpy(mjm.geom_rgba).repeat(num_envs, 1, 1)
        self._index_model()
        self.forward()

    def _index_model(self):
        """Look up once where every robot and cube quantity sits in the state vectors."""
        mjm = self.model
        tensor = lambda values, kind=torch.long: torch.as_tensor(np.asarray(values), dtype=kind)
        joints = [mjm.joint(name).id for name in ARM_JOINTS]
        self.arm_qpos = tensor(mjm.jnt_qposadr[joints])
        self.arm_qvel = tensor(mjm.jnt_dofadr[joints])
        self.arm_ctrl = tensor([mjm.actuator(name.removesuffix("_joint")).id for name in ARM_JOINTS])
        self.finger_ctrl = mjm.actuator("rq_fingers_actuator").id
        self.tcp_site = mjm.site("tcp").id
        self.cube_qpos_start = int(mjm.joint("cube0").qposadr[0])
        self.cube_qvel_start = int(mjm.joint("cube0").dofadr[0])
        self.cube_geoms = tensor([mjm.geom(f"cube{i}").id for i in range(CUBES)])
        self.cube_half = tensor(CUBE_HALF, torch.float32)
        names = [mjm.body(int(b)).name or "" for b in mjm.geom_bodyid]
        self.geom_is_robot = tensor([n.startswith(("ur_", "rq_")) for n in names], torch.bool)
        geom_cube = np.full(mjm.ngeom, -1)
        geom_side = np.full(mjm.ngeom, -1)
        geom_cube[self.cube_geoms.numpy()] = np.arange(CUBES)
        self.pad_geoms = [mjm.geom(f"rq_{side}_pad{k}").id for side in ("left", "right") for k in (1, 2)]
        geom_side[self.pad_geoms] = [0, 0, 1, 1]
        self.geom_cube, self.geom_pad = tensor(geom_cube), tensor(geom_side)
        self.pad_size = tensor(mjm.geom_size[self.pad_geoms], torch.float32)

    # State views of the cubes, shaped (worlds, cubes, ...). Writing to them moves cubes.
    @property
    def cube_pose(self):
        start = self.cube_qpos_start
        return self.qpos[:, start:start + 7 * CUBES].view(self.num_envs, CUBES, 7)

    @property
    def cube_velocity(self):
        start = self.cube_qvel_start
        return self.qvel[:, start:start + 6 * CUBES].view(self.num_envs, CUBES, 6)

    def seconds(self, world=0):
        """Simulated time of one world since the program started."""
        return float(self.world_data[world].time)

    def _advance(self, world, count):
        """Copy one world into MuJoCo, step it (count = 0: only compute), and copy it back."""
        model, data = self.model, self.world_data[world]
        data.qpos[:] = self.qpos[world].numpy()
        data.qvel[:] = self.qvel[world].numpy()
        data.ctrl[:] = self.ctrl[world].numpy()
        if count:
            mujoco.mj_step(model, data, count)
        else:
            mujoco.mj_forward(model, data)
        for tensor, values in ((self.qpos, data.qpos), (self.qvel, data.qvel),
                               (self.tcp, data.site_xpos[self.tcp_site]),
                               (self.tcp_matrix, data.site_xmat[self.tcp_site].reshape(3, 3)),
                               (self.pad_centres, data.geom_xpos[self.pad_geoms]),
                               (self.pad_matrices, data.geom_xmat[self.pad_geoms].reshape(4, 3, 3))):
            tensor[world].numpy()[...] = values
        number = data.ncon
        row = data.contact.efc_address[:number]
        # With the elliptic friction cone a contact's first constraint row is its normal force.
        force = np.where(row >= 0, data.efc_force[np.maximum(row, 0)] if data.nefc else 0.0, 0.0)
        self.contacts_by_world[world] = (data.contact.geom[:number].copy(), force)

    def forward(self):
        list(self.pool.map(lambda world: self._advance(world, 0), range(self.num_envs)))

    def step(self, count=1):
        """Advance every world by count time steps."""
        list(self.pool.map(lambda world: self._advance(world, count), range(self.num_envs)))

    def contacts(self):
        """Active contacts: world, the two geoms and the normal force of each."""
        geoms = torch.as_tensor(np.concatenate([g for g, _ in self.contacts_by_world]), dtype=torch.long).view(-1, 2)
        force = torch.as_tensor(np.concatenate([f for _, f in self.contacts_by_world]), dtype=torch.float32)
        world = torch.repeat_interleave(torch.arange(self.num_envs),
                                        torch.tensor([len(f) for _, f in self.contacts_by_world]))
        return world, geoms, force

    def close(self):
        self.pool.shutdown()
