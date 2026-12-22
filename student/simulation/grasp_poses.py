"""Generate and rank grasps for one already-selected entity using the execution scene."""
import numpy as np
import torch

import api
from .executor import GAPS, PAD_REACH


def _orientations(axes, offsets):
    # Try both pairs of side faces, including oblique access from either side.
    edges = axes[:, np.argsort(np.abs(axes[2]))[:2]].T
    for edge in edges:
        flat = edge.copy()
        flat[2] = 0
        flat /= np.linalg.norm(flat)
        sideways = np.array([-flat[1], flat[0], 0.])
        closings = [edge.copy()]
        if abs(edge[2]) >= 0.04:
            closings.append(flat)
        for yaw in np.deg2rad(offsets):
            closings.append(np.cos(yaw)*flat + np.sin(yaw)*sideways)
        for closing in closings:
            closing /= np.linalg.norm(closing)
            if closing[1] > 0:
                closing = -closing
            down = np.array([0., 0., -1.])
            approach = down - closing * np.dot(down, closing)
            approach /= np.linalg.norm(approach)
            across = np.cross(closing, approach)
            for degrees in (0, 15, -15, 30, -30, 45, -45):
                angle = np.deg2rad(degrees)
                direction = np.cos(angle) * approach + np.sin(angle) * across
                yield np.stack((np.cross(closing, direction), closing, direction), axis=1)


def _box_clearance(centres, cube_axes, half, rotation, origin):
    """Signed separating-axis clearance between each oriented cube and a gripper box."""
    centres = (centres - origin) @ rotation
    relative = rotation.T @ cube_axes
    face_axes = relative.transpose(0, 2, 1)
    identity = np.broadcast_to(np.eye(3), face_axes.shape)
    cross = np.cross(identity[:, :, None], face_axes[:, None, :]).reshape(len(half), 9, 3)
    directions = np.concatenate((identity, face_axes, cross), axis=1)
    lengths = np.linalg.norm(directions, axis=-1)
    directions /= np.maximum(lengths[..., None], 1e-12)
    centre_projection = (directions * centres[:, None]).sum(axis=-1)
    cube_radius = half[:, None] * np.abs(directions @ relative).sum(axis=-1)
    absolute = np.abs(directions)
    valid = lengths > 1e-6

    def clearance(box_centre, box_half):
        gap = np.abs(centre_projection - directions @ box_centre) - cube_radius - absolute @ box_half
        return np.where(valid, gap, -np.inf).max(axis=1)
    return clearance


def ranked_grasps(centres, axes, half, target, neighbour_buffer=0.):
    """Return feasible (TCP position, rotation, opening) in clearance order.

    A pad box is swept continuously along the straight approach. Its closing sweep is
    checked against neighbours separately, since contact with the target is intentional.
    The table, the finger carriers and the open jaw passage over the target also matter.
    """
    centre = centres[target]
    near = np.linalg.norm(centres-centre, axis=1) < 0.30
    neighbours = np.flatnonzero(near) != target
    local_centres, local_axes, local_half = centres[near], axes[near], half[near]
    surface = centre[2] + half[target] * abs(axes[target][2]).sum()
    def candidates(extra_room, offsets, contacts):
        choices = []
        for R in _orientations(axes[target], offsets):
            choices.extend(poses_for(R, extra_room, contacts))
        return choices

    def poses_for(R, extra_room, contacts):
        approach, closing = R[:, 2], R[:, 1]
        width = 2 * half[target] * abs(axes[target].T @ closing).sum()
        opening = min(api.GRIPPER_MAX_OPENING - 0.002, width + extra_room)
        if opening < width + 0.004:
            return
        tip_open, tip_closed = np.interp([opening, width], GAPS, PAD_REACH)
        # Accounts for all four lower pad corners when the tool is tilted.
        floor = (0.011 * abs(R[2, 0]) + (opening/2+0.008) * abs(closing[2])
                 + max(tip_open, tip_closed) * abs(approach[2]) + 0.0015)
        for inset, offset in contacts:
            # Offset along the pad face, keeping the cube centred between the jaws.
            position = centre - approach * inset + R[:, 0] * offset
            position -= approach * max(0., floor-position[2]) / -approach[2]
            # Do not lift the pads so far that their contact faces miss the cube.
            if np.dot(centre-position, approach) > tip_closed + half[target] - 0.004:
                continue
            clearance = _box_clearance(local_centres, local_axes, local_half, R, position)
            travel = max(api.APPROACH_DISTANCE, (api.SAFE_HEIGHT-position[2])/-approach[2])
            margins = []
            for sign in (-1., 1.):
                pad_y = sign*(opening/2+0.004)
                length = 0.0375 + travel
                # Open pads: includes the target and every obstacle.
                gap = clearance([0.,pad_y,tip_open-length/2], [0.011,0.004,length/2])
                margins.append((gap - neighbours * neighbour_buffer).min())
                if neighbours.any():
                    y_mid = sign*((opening+width)/4+0.004)
                    gap = clearance([0.,y_mid,tip_closed-0.01875],
                                    [0.011,0.004+(opening-width)/4,0.01875])
                    margins.append(gap[neighbours].min() - neighbour_buffer)
                # Approximate each wider linkage behind the pad during approach.
                length = travel+0.045
                gap = clearance([0.,pad_y+sign*0.006,tip_open-0.0375-length/2],
                                [0.013,0.009,length/2])
                margins.append((gap - neighbours * neighbour_buffer).min())
            margin = min(margins)
            if margin < 0.0003:
                continue
            # The intentional open-pad/target gap is only a few mm. Prefer clearance to
            # other cubes, a sound grip depth, and easy wrist travel among similar poses.
            outside = clearance([0.,0.,-travel/2-0.018],
                                [0.013,opening/2+0.009,travel/2+0.018])
            room = min(0.035, outside[neighbours].min()) if neighbours.any() else 0.035
            score = min(margin,0.015) + 0.30*np.clip(room,-0.02,0.035)
            score -= 0.0015*(1+approach[2]) + 0.0006*(1-abs(closing[1]))
            score -= 0.008*(1-np.abs(axes[target].T @ closing).max())
            score -= 0.08 * np.linalg.norm(position-centre)
            yield score, torch.tensor(position, dtype=torch.float32), torch.tensor(R, dtype=torch.float32), float(opening)

    centred = [(min(depth, half[target]*0.8), 0.) for depth in (0.004, 0.012)]
    choices = candidates(0.009, (-30,-15,15,30), centred)
    if not choices:
        # A post can leave room for just one end of a pad. Seek a two-sided
        # pinch at a different depth or off-centre along the face of the same cube.
        contacts = [(depth, offset * half[target]) for depth in (0.004,0.012,0.018) for offset in (0.,-0.65,0.65)]
        for extra in (0.005, 0.009):
            choices.extend(candidates(extra, (-45,-30,-15,15,30,45), contacts))
    choices.sort(key=lambda choice: choice[0], reverse=True)
    return [(p,r,g) for _,p,r,g in choices], float(surface)
