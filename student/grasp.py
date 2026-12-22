"""Public RGB-D pixel, position and orientation helpers for the planner exercise."""
import math

import torch

import api


# ---------------------------------------------------------------- tool 1: grasp point
def pixel_to_base(u, v, depth, K, T_base_camera):
    """Convert the surface point seen at pixel (u, v) into the base frame.

    u, v           column and row of the pixel
    depth          (H, W) depth picture of the same frame (distance along the optical axis, m)
    K              (3, 3) camera intrinsics
    T_base_camera  (4, 4) transform from the camera frame to the base frame
    Returns (point, "") with point of shape (3,) in metres, or (None, reason) on failure.
    The result is the visible surface point, not the centre of a cube.
    """
    u, v = float(u), float(v)
    height, width = depth.shape
    if not (math.isfinite(u) and math.isfinite(v)):
        return None, f"pixel coordinates ({u}, {v}) are not finite"
    col, row = round(u), round(v)
    if not (0 <= col < width and 0 <= row < height):
        return None, f"pixel ({u:g}, {v:g}) is outside the {width}x{height} image"
    distance = float(depth[row, col])
    if not math.isfinite(distance) or distance <= 0:
        return None, f"pixel ({col}, {row}) has an invalid depth: {distance}"
    if distance >= api.DEPTH_LIMIT - 1e-3:
        return None, f"pixel ({col}, {row}) sees nothing (depth at the limit of {api.DEPTH_LIMIT} m)"
    K = torch.as_tensor(K, dtype=torch.float64).cpu()
    T = torch.as_tensor(T_base_camera, dtype=torch.float64).cpu()
    in_camera = distance * torch.linalg.solve(K, torch.tensor([u, v, 1.0], dtype=torch.float64))
    point = T[:3, :3] @ in_camera + T[:3, 3]
    return point.float().to(depth.device), ""


# ---------------------------------------------------------------- tool 2: grasp pose
def down_pose():
    """The downward grasp pose for a vertical approach:

    approach axis TCP +Z = base -Z (straight down); closing axis TCP Y = base -Y (the pads close
    along the base y axis).
    """
    return torch.tensor([[1.0, 0.0, 0.0],
                         [0.0, -1.0, 0.0],
                         [0.0, 0.0, -1.0]])


# ---------------------------------------------------------------- choosing pixels in the picture
def row_pixels(obs, rows):
    """(N, 2) interior pixels [u, v] for the requested rows; (-1, -1) for missing rows."""
    pixels = torch.full((len(rows), 2), -1, dtype=torch.long, device=rows.device)
    if "pixels" in obs:
        valid = (rows >= 0) & (rows < obs["pixels"].shape[1])
        pixels[valid] = obs["pixels"][valid, rows[valid]]
        return pixels
    for world, row in enumerate(rows.tolist()):
        if not 0 <= row < api.MAX_CANDIDATES:
            continue
        v, u = (obs["labels"][world] == row + 1).nonzero(as_tuple=True)
        if len(u):
            # the visible pixel closest to the centroid, so that it lies on this cube
            best = ((u - u.float().mean()) ** 2 + (v - v.float().mean()) ** 2).argmin()
            pixels[world] = torch.stack([u[best], v[best]])
    return pixels


def pixel_rows(obs, pixels):
    """(N,): the candidate row each pixel belongs to; -1 if it is not on a cube."""
    labels = obs["labels"]
    world = torch.arange(len(pixels), device=pixels.device)
    u, v = pixels[:, 0], pixels[:, 1]
    inside = (u >= 0) & (v >= 0) & (u < labels.shape[2]) & (v < labels.shape[1])
    found = labels[world, v.clamp(0, labels.shape[1] - 1), u.clamp(0, labels.shape[2] - 1)] - 1
    return torch.where(inside, found, -1)
