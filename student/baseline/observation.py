"""Search and gripper-clearance features measured from the public overhead RGB-D frame."""
import numpy as np
import torch

import api


def red_clearance(obs):
    """Return visible red area (m²) and the clearest pair of opposing finger passages [0,1]."""
    out = torch.zeros(len(obs["mask"]), 2)
    focal = float(api.CAMERA_K[0, 0])
    cx, cy = api.CAMERA_K[:2, 2].tolist()
    for world, rows in enumerate(obs["candidates"]):
        targets = rows[:, 5] > 0.5
        if not targets.any():
            continue
        pixels = obs["pixels"][world, targets].numpy()
        u, v = np.round(np.median(pixels, axis=0)).astype(int)
        y, x = np.mgrid[max(0,v-22):min(api.IMAGE_HEIGHT,v+23), max(0,u-22):min(api.IMAGE_WIDTH,u+23)]
        rgb = obs["rgb"][world].numpy()[y,x]
        depth = obs["depth"][world].numpy()[y,x]
        labels = obs["labels"][world].numpy()[y,x]
        red = np.isin(labels, np.flatnonzero(targets.numpy())+1)
        if not red.any():
            continue
        scale = depth / focal
        dx, dy = (x-cx)*scale, (cy-y)*scale
        dx -= np.median(dx[red])
        dy -= np.median(dy[red])
        green = (rgb[...,1] > 1.3*rgb[...,0]) & (rgb[...,1] > 1.18*rgb[...,2])
        obstacle = green & (depth <= np.median(depth[red]) + 0.014)
        # Search both finger passages together. A clear patch on just one side is insufficient.
        best = 0.
        for angle in np.arange(12) * np.pi/12:
            across = dx*np.cos(angle) + dy*np.sin(angle)
            along = -dx*np.sin(angle) + dy*np.cos(angle)
            band = (abs(across) >= 0.010) & (abs(across) <= 0.024) & (abs(along) <= 0.012)
            left, right = band & (across<0), band & (across>0)
            if left.any() and right.any():
                best = max(best, 1-max(obstacle[left].mean(), obstacle[right].mean()))
        out[world] = torch.tensor([np.square(scale[red]).sum(), best])
    return out


def search_features(obs):
    """Per-row top layer, local clearing priority, exposed red and obstructed red."""
    rows, mask = obs["candidates"], obs["mask"]
    red = rows[..., 5] > 0.5
    seen = red.any(1)
    area, passage = red_clearance(obs).T
    exposed = (red & mask).any(1) & (area >= 0.00015) & (passage >= 0.90)
    green = mask & ~red
    height = rows[..., 2] * api.HEIGHT_SCALE
    highest = height.masked_fill(~green, -torch.inf).amax(1, keepdim=True)
    top = green & (height >= highest - 0.005)
    xy = rows[..., :2] * api.POSITION_SCALE
    distance = torch.cdist(xy, xy).masked_fill(~red[:,None,:], torch.inf).amin(2)
    near = green & (distance <= 0.065)
    local_top = height.masked_fill(~near, -torch.inf).amax(1, keepdim=True)
    local = near * (1 - distance.clamp(max=0.065)/0.080) * (0.55 + 0.45*(height >= local_top-0.008))
    return torch.stack((top & ~seen[:,None], local * (~exposed)[:,None],
                        red & exposed[:,None], red & ~exposed[:,None]), dim=2)
