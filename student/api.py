"""Public interface: robot and gripper parameters, camera calibration, scene coordinates,
observation helpers and the planner.

The baseline and your policy use the same information.  See the README.
Units: metres, radians, seconds, newtons.
Base frame: the origin is on the table below the centre of the robot base, x points towards
the mound, z points up.
"""
import json
import math
from pathlib import Path

import torch

# ---------------------------------------------------------------- arm (enforced by the common executor)
JOINT_SPEED_LIMIT = math.radians(54.0)           # rad/s per joint (30% of the UR5e rating)
JOINT_ACCELERATION_LIMIT = math.radians(40.0)    # rad/s^2 per joint
CONTROL_PERIOD = 0.04                            # seconds between controller updates

# ---------------------------------------------------------------- gripper and pick motion
# The TCP (tool centre point) is the pinch point between the two finger pads.
# TCP frame: +Z is the approach axis (from the gripper towards the object), Y is the closing axis.
GRIPPER_MAX_OPENING = 0.085                      # largest gap between the pads
APPROACH_OPENING = 0.070                         # gap the pads are opened to before approaching
EMPTY_OPENING = 0.015                            # a smaller gap after closing means nothing was caught
                                                 # (the smallest cube has a 21 mm edge)
APPROACH_DISTANCE = 0.10                         # shortest straight approach along the approach axis
SAFE_HEIGHT = 0.30                               # TCP height while carrying; a pre-grasp from above is not lower
FORCE_LIMIT, FORCE_LIMIT_PEAK = 14.0, 30.0       # the approach stops above the first for two control periods,
                                                 # or above the second at once

# ---------------------------------------------------------------- calibration of the fixed overhead camera
# Camera frame (OpenCV convention): x to the right of the image, y down the image, z along the optical axis.
# A depth value is the distance along the optical axis.  Pixel (u, v): u is the column, v the row,
# (0, 0) is the top left corner.
IMAGE_HEIGHT, IMAGE_WIDTH = 240, 320
CAMERA_POSITION = (0.46, -0.02, 1.02)
CAMERA_FOVY = 44.0                               # vertical field of view in degrees
_FOCAL = (IMAGE_HEIGHT / 2) / math.tan(math.radians(CAMERA_FOVY / 2))
CAMERA_K = torch.tensor([[_FOCAL, 0.0, (IMAGE_WIDTH - 1) / 2],
                         [0.0, _FOCAL, (IMAGE_HEIGHT - 1) / 2],
                         [0.0, 0.0, 1.0]], dtype=torch.float64)
T_BASE_CAMERA = torch.tensor([[1.0, 0.0, 0.0, CAMERA_POSITION[0]],      # camera frame -> base frame
                              [0.0, -1.0, 0.0, CAMERA_POSITION[1]],
                              [0.0, 0.0, -1.0, CAMERA_POSITION[2]],
                              [0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
DEPTH_LIMIT = 4.0                                # a depth of this value means the pixel sees nothing

# ---------------------------------------------------------------- scene and observation
CUBES = 91                                       # one red and 90 green physical cubes
MAX_CANDIDATES = 72                              # fixed number of rows in the policy observation
MAX_PICKS = 100                                  # picks per episode at most
CHANNELS = ("x", "y", "height", "width", "length", "is_red")     # the columns of obs["candidates"]
MOUND_CENTRE = (0.46, -0.02)                     # X, Y of the mound
MOUND_RADIUS = 0.22                              # cubes farther from the centre are not listed as candidates
POSITION_SCALE = 0.2                             # metres meant by 1 in the x and y columns
HEIGHT_SCALE = 0.2                               # metres meant by 1 in the height column
SIZE_SCALE = 0.07                                # metres meant by 1 in the width and length columns
TRAY_CENTRE = (0.55, -0.30)                      # the tray for the red cube
TRAY_HALF = (0.062, 0.056)                       # half length and half width inside the tray
TRAY_FLOOR = 0.006                               # height of the tray floor


def _read_slots():
    """The places for green cubes from placement.json, in the order of their ids."""
    data = json.loads((Path(__file__).resolve().parent / "assets" / "placement.json").read_text(encoding="utf-8"))
    slots = sorted(data["green_slots"], key=lambda slot: slot["id"])
    return torch.tensor([[slot["x"], slot["y"]] for slot in slots], dtype=torch.float32)


PLACE_SLOTS = _read_slots()                      # (24, 2): the k-th cube set down goes to row k (X, Y)
MAX_GREEN = len(PLACE_SLOTS)                     # green cubes that can be set down in one episode

# info["outcome"]: what became of the pick; info["plan_reason"]: what the planner said
OUTCOMES = ("none", "invalid_target", "unreachable", "collision_stop", "empty_grasp", "dropped",
            "removed", "delivered", "misplaced", "timeout", "no_free_place", "blocked")
PLAN_REASONS = ("ok", "invalid_position", "invalid_rotation", "unreachable_pregrasp", "unreachable_grasp",
                "unreachable_lift", "blocked_approach")

# ---------------------------------------------------------------- restrictions (checked when a policy is loaded)
FORBIDDEN_MODULES = ("environment", "simulation", "train", "validate",                    # framework internals
                     "mujoco", "mujoco_warp", "warp",                                    # the simulator
                     "sys", "gc", "inspect", "importlib", "builtins", "ctypes",          # ways around the interface
                     "subprocess", "multiprocessing", "socket")                          # processes and network
FORBIDDEN_CALLS = ("eval", "exec", "__import__")


# ---------------------------------------------------------------- planner
def plan_grasp(position_base, rotation_base_tcp):
    """Check whether a grasp pose can be executed.

    position_base      (3,)    TCP grasp point in the base frame
    rotation_base_tcp  (3, 3)  rotation of the TCP relative to the base
    Returns a Plan: ok, reason (see PLAN_REASONS), approach, pregrasp, lift, ...  Only the geometry
    of the arm is used; contact with cubes is not checked.  The environment uses this planner.
    """
    from simulation import planner
    return planner.plan_grasp(position_base, rotation_base_tcp)


# ---------------------------------------------------------------- cube information from the observation
def column(obs, name):
    """(N, MAX_CANDIDATES): the column `name` of obs["candidates"] (normalised values)."""
    return obs["candidates"][..., CHANNELS.index(name)]


def cube_positions(obs):
    """(N, MAX_CANDIDATES, 3): X, Y of the representative pixel and Z of the region's top (m).

    Empty rows have no meaning.
    """
    x = MOUND_CENTRE[0] + POSITION_SCALE * column(obs, "x")
    y = MOUND_CENTRE[1] + POSITION_SCALE * column(obs, "y")
    return torch.stack([x, y, HEIGHT_SCALE * column(obs, "height")], dim=-1)


def cube_sizes(obs):
    """(N, MAX_CANDIDATES, 2): extent along x and y of what is visible of each row (m)."""
    return SIZE_SCALE * torch.stack([column(obs, "width"), column(obs, "length")], dim=-1)


def selected(obs, rows):
    """Read one candidate per world. Missing rows give valid=False, NaN geometry and is_red=False."""
    world = torch.arange(len(rows), device=rows.device)
    count = obs["candidates"].shape[1]
    index = rows.clamp(0, count - 1)
    if "pixels" in obs:
        present = obs["pixels"][world, index, 0] >= 0
    else:
        present = obs["candidates"][world, index].ne(0).any(dim=-1)
    valid = (rows >= 0) & (rows < count) & present
    return dict(position=cube_positions(obs)[world, index].masked_fill(~valid[:, None], float("nan")),
                size=cube_sizes(obs)[world, index].masked_fill(~valid[:, None], float("nan")),
                is_red=valid & (column(obs, "is_red")[world, index] > 0.5), valid=valid)
