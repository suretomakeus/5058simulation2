"""Candidate regions and representative pixels from one calibrated RGB-D image."""
import numpy as np
import torch

import api


def candidates_from_rgbd(rgb, depth):
    """Return padded feature rows, interior [u,v] pixels and image-derived region labels."""
    rgb, depth = rgb.numpy(), depth.numpy()
    height, width = depth.shape
    v, u = np.ogrid[:height, :width]
    camera_x, camera_y, camera_z = api.CAMERA_POSITION
    focal = float(api.CAMERA_K[0, 0])
    x = camera_x + (u - float(api.CAMERA_K[0, 2])) * depth / focal
    y = camera_y - (v - float(api.CAMERA_K[1, 2])) * depth / focal
    z = camera_z - depth
    r, g, b = rgb.transpose(2, 0, 1)
    red = (r > 1.35 * g) & (r > 1.35 * b)
    green = (g > 1.30 * r) & (g > 1.18 * b)
    heap = np.hypot(x - api.MOUND_CENTRE[0], y - api.MOUND_CENTRE[1]) < api.MOUND_RADIUS
    remaining = (red | green) & heap & np.isfinite(depth) & (depth > 0) & (z > 0.005)

    def joined(axis):
        return ((np.abs(np.diff(depth, axis=axis)) < 0.004)
                & (np.abs(np.diff(rgb, axis=axis)).max(axis=2) < 0.09)
                & ~np.diff(red, axis=axis))

    across, down = joined(1), joined(0)
    regions = []
    for sy, sx in zip(*np.nonzero(remaining)):
        if not remaining[sy, sx]:
            continue
        stack = [(sy, sx)]
        remaining[sy, sx] = False
        points = []
        while stack:
            py, px = stack.pop()
            points.append((py, px))
            for ny, nx, linked in ((py, px-1, px > 0 and across[py, px-1]),
                                   (py, px+1, px+1 < width and across[py, px]),
                                   (py-1, px, py > 0 and down[py-1, px]),
                                   (py+1, px, py+1 < height and down[py, px])):
                if linked and remaining[ny, nx]:
                    remaining[ny, nx] = False
                    stack.append((ny, nx))
        is_red = bool(red[sy, sx])
        if len(points) < 9 and not is_red:
            continue
        yy, xx = np.array(points).T
        y0, x0 = yy.min(), xx.min()
        region = np.zeros((yy.max()-y0+1, xx.max()-x0+1), dtype=bool)
        region[yy-y0, xx-x0] = True
        inner = region
        while True:
            eroded = np.lib.stride_tricks.sliding_window_view(np.pad(inner, 1), (3, 3)).all(axis=(-2, -1))
            if not eroded.any():
                break
            inner = eroded
        if inner is region and not is_red:
            continue
        iy, ix = np.nonzero(inner)
        iy, ix = iy+y0, ix+x0
        best = np.argmin((iy-yy.mean())**2 + (ix-xx.mean())**2)
        py, px = iy[best], ix[best]
        features = [(x[py, px]-api.MOUND_CENTRE[0])/api.POSITION_SCALE,
                    (y[py, px]-api.MOUND_CENTRE[1])/api.POSITION_SCALE,
                    z[yy, xx].max()/api.HEIGHT_SCALE, np.ptp(x[yy, xx])/api.SIZE_SCALE,
                    np.ptp(y[yy, xx])/api.SIZE_SCALE, float(is_red)]
        regions.append((py, px, yy, xx, features))

    # If there are many fragments, keep red and large regions first, then number by image position.
    regions.sort(key=lambda item: (item[4][-1], len(item[2])), reverse=True)
    rows = torch.zeros(api.MAX_CANDIDATES, len(api.CHANNELS))
    pixels = torch.full((api.MAX_CANDIDATES, 2), -1, dtype=torch.long)
    labels = np.zeros(depth.shape, dtype=np.int32)
    for i, (py, px, yy, xx, features) in enumerate(sorted(regions[:api.MAX_CANDIDATES], key=lambda item: item[:2])):
        rows[i] = torch.tensor(features)
        pixels[i] = torch.tensor([px, py])
        labels[yy, xx] = i + 1
    return rows, pixels, torch.from_numpy(labels)
