"""Compact public RGB-D feature extraction for my_policy v4 (15 candidate, 10 robot dims).

Uses strictly public RGB-D frames, candidates, robot state, and constants from api.py.
"""
import numpy as np
import torch

import api

HOME_XY = (0.24, -0.34)
NUM_CHANNELS = 15
ROBOT_DIM = 10


def analyze_red(obs):
    """Measure red area, pad-matched opposing finger passage, and counterfactual post gains."""
    n = len(obs["mask"])
    m = obs["candidates"].size(1)
    area = torch.zeros(n)
    passage = torch.zeros(n)
    exposed = torch.zeros(n, dtype=torch.bool)
    delta_passage = torch.zeros(n, m)
    one_side_gain = torch.zeros(n, m)

    focal = float(api.CAMERA_K[0, 0])
    cx, cy = api.CAMERA_K[:2, 2].tolist()
    cam_z = float(api.CAMERA_POSITION[2])
    angles = np.arange(12) * (np.pi / 12.0)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    for world in range(n):
        rows = obs["candidates"][world]
        mask_w = obs["mask"][world]
        targets = rows[:, 5] > 0.5
        if not bool(targets.any()):
            continue

        pixels = obs["pixels"][world, targets].numpy()
        valid_px = pixels[:, 0] >= 0
        if not valid_px.any():
            continue
        u, v = np.round(np.median(pixels[valid_px], axis=0)).astype(int)
        y0, y1 = max(0, v - 26), min(api.IMAGE_HEIGHT, v + 27)
        x0, x1 = max(0, u - 26), min(api.IMAGE_WIDTH, u + 27)
        yy, xx = np.mgrid[y0:y1, x0:x1]

        rgb = obs["rgb"][world].numpy()[y0:y1, x0:x1]
        depth = obs["depth"][world].numpy()[y0:y1, x0:x1]
        lbl = obs["labels"][world].numpy()[y0:y1, x0:x1]
        red_mask = np.isin(lbl, np.flatnonzero(targets.numpy()) + 1)
        if not red_mask.any():
            continue

        scale = depth / focal
        dx = (xx - cx) * scale
        dy = (cy - yy) * scale
        dx = dx - np.median(dx[red_mask])
        dy = dy - np.median(dy[red_mask])
        red_depth = float(np.median(depth[red_mask]))
        red_area = float(np.square(scale[red_mask]).sum())
        area[world] = red_area

        # Exact baseline band for real 21mm red cubes (immune to 45-deg bbox inflation);
        # widen only when visible area indicates a larger warmup cube.
        if red_area <= 0.00060:
            r_in, r_out = 0.010, 0.024
        else:
            r_in = 0.5 * float(np.sqrt(red_area))
            r_out = r_in + 0.014

        green = (rgb[..., 1] > 1.30 * rgb[..., 0]) & (rgb[..., 1] > 1.18 * rgb[..., 2])
        obstacle = green & (depth <= red_depth + 0.014)

        best_pass = 0.0
        best_after = np.zeros(m, dtype=np.float32)
        best_side = np.zeros(m, dtype=np.float32)

        for ca, sa in zip(cos_a, sin_a):
            across = dx * ca + dy * sa
            along = -dx * sa + dy * ca
            abs_ac = np.abs(across)
            abs_al = np.abs(along)
            band = (abs_ac >= r_in) & (abs_ac <= r_out) & (abs_al <= 0.012)
            left, right = band & (across < 0), band & (across > 0)
            cnt_l, cnt_r = int(left.sum()), int(right.sum())
            if cnt_l > 0 and cnt_r > 0:
                ol_mask = left & obstacle
                or_mask = right & obstacle
                occ_l = float(ol_mask.sum())
                occ_r = float(or_mask.sum())
                pw = 1.0 - max(occ_l / cnt_l, occ_r / cnt_r)
                if pw > best_pass:
                    best_pass = pw

                rm_l = np.bincount(lbl[ol_mask], minlength=m + 1)[1:m + 1].astype(np.float32)
                rm_r = np.bincount(lbl[or_mask], minlength=m + 1)[1:m + 1].astype(np.float32)
                clear_after = 1.0 - np.maximum(
                    np.maximum(0.0, occ_l - rm_l) / cnt_l,
                    np.maximum(0.0, occ_r - rm_r) / cnt_r,
                )
                best_after = np.maximum(best_after, clear_after)
                best_side = np.maximum(best_side, np.maximum(rm_l / cnt_l, rm_r / cnt_r))

        green_valid = (mask_w & ~targets).numpy()
        red_xy = (rows[targets, :2] * api.POSITION_SCALE).numpy().mean(axis=0)
        red_z = cam_z - red_depth
        cand_xy = (rows[:, :2] * api.POSITION_SCALE).numpy()
        cand_z = (rows[:, 2] * api.HEIGHT_SCALE).numpy()
        dists = np.linalg.norm(cand_xy - red_xy[None, :], axis=1)
        overhang = green_valid & (dists < 0.045) & (cand_z > red_z + 0.018)
        best_side = np.where(overhang, np.maximum(best_side, 0.45), best_side)

        best_after = np.where(green_valid, best_after, 0.0)
        best_side = np.where(green_valid, best_side, 0.0)

        passage[world] = best_pass
        delta_passage[world] = torch.from_numpy(np.maximum(0.0, best_after - best_pass))
        one_side_gain[world] = torch.from_numpy(best_side)

        red_present = bool((targets & mask_w).any())
        is_open = red_present and red_area >= 0.00015 and best_pass >= 0.90
        exposed[world] = is_open

    return dict(
        area=area,
        passage=passage,
        exposed=exposed,
        delta_passage=delta_passage,
        one_side_gain=one_side_gain,
    )


def candidate_geometry(obs):
    """Compute metric pixel area (m^2) and local opposing finger clearance [0,1] per candidate."""
    n = len(obs["mask"])
    m = obs["candidates"].size(1)
    area = torch.zeros(n, m)
    self_clear = torch.zeros(n, m)

    focal = float(api.CAMERA_K[0, 0])
    cam_z = float(api.CAMERA_POSITION[2])
    angles = np.arange(6) * (np.pi / 6.0)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    for world in range(n):
        rows = obs["candidates"][world].numpy()
        px_all = obs["pixels"][world].numpy()
        depth = obs["depth"][world].numpy()
        lbl = obs["labels"][world].numpy()
        scale = depth / focal
        z_map = cam_z - depth

        counts = np.bincount(lbl.ravel(), weights=np.square(scale.ravel()), minlength=m + 1)[1:m + 1]
        area[world] = torch.from_numpy(counts.astype(np.float32))

        for g in np.flatnonzero(px_all[:, 0] >= 0):
            if rows[g, 5] > 0.5:
                self_clear[world, g] = 1.0
                continue
            ug, vg = int(px_all[g, 0]), int(px_all[g, 1])
            y0, y1 = max(0, vg - 19), min(api.IMAGE_HEIGHT, vg + 20)
            x0, x1 = max(0, ug - 19), min(api.IMAGE_WIDTH, ug + 20)
            sub_lbl = lbl[y0:y1, x0:x1]
            sub_z = z_map[y0:y1, x0:x1]
            sub_s = scale[y0:y1, x0:x1]
            zg = float(rows[g, 2] * api.HEIGHT_SCALE)
            other = (sub_lbl > 0) & (sub_lbl != (g + 1)) & (sub_z >= zg - 0.022)
            if not other.any():
                self_clear[world, g] = 1.0
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            dx = (xx - ug) * sub_s
            dy = (vg - yy) * sub_s
            min_side = float(min(rows[g, 3], rows[g, 4]) * api.SIZE_SCALE)
            hg = 0.5 * float(np.clip(min_side, 0.022, 0.056))
            r_in, r_out = hg + 0.002, hg + 0.025
            best = 0.0
            for ca, sa in zip(cos_a, sin_a):
                across = dx * ca + dy * sa
                along = -dx * sa + dy * ca
                band = (np.abs(across) >= r_in) & (np.abs(across) <= r_out) & (np.abs(along) <= 0.012)
                left, right = band & (across < 0), band & (across > 0)
                if left.any() and right.any():
                    val = 1.0 - max(float(other[left].mean()), float(other[right].mean()))
                    if val > best:
                        best = val
            self_clear[world, g] = best

    return area, self_clear


def build_features(obs, arm_xy=None, dig_xy=None, dig_valid=None, cleared_pockets=None):
    """Build compact 14-channel candidate features, 10-dim robot state, and auxiliary dict."""
    rows = obs["candidates"]
    mask = obs["mask"]
    n, m, _ = rows.shape
    valid = obs["pixels"][..., 0] >= 0
    xy_rel = rows[..., :2] * api.POSITION_SCALE
    xy_base = xy_rel + torch.tensor(api.MOUND_CENTRE, dtype=rows.dtype)
    height = rows[..., 2] * api.HEIGHT_SCALE
    red = (rows[..., 5] > 0.5) & valid
    green = mask & ~red
    seen = red.any(dim=1)

    red_info = analyze_red(obs)
    area, self_clear = candidate_geometry(obs)
    exposed_world = red_info["exposed"]

    distances = torch.cdist(xy_rel, xy_rel)
    nearby52 = (distances < 0.052) & valid[:, None]
    overhead_norm = (rows[..., 2][:, None, :] - rows[..., 2][:, :, None]).masked_fill(~nearby52, 0.0).amax(dim=2)
    overhead_m = overhead_norm * api.HEIGHT_SCALE

    # Crisp pocket-structure detectors: lids (~29 cm^2, z in 72-95 mm) and covers (z >= 100 mm).
    exposed_lid = (
        green
        & (area >= 0.00185)
        & (height >= 0.072)
        & (height <= 0.095)
        & (overhead_m <= 0.006)
    )
    pocket_cover = green & (height >= 0.100) & (overhead_m <= 0.006)

    not_cleared = torch.ones(n, m, dtype=torch.bool)
    if cleared_pockets is not None:
        for w in range(n):
            pts = cleared_pockets[w]
            if pts:
                c = torch.tensor(pts, dtype=xy_base.dtype)
                not_cleared[w] = torch.cdist(xy_base[w], c).amin(dim=1) >= 0.055

    if dig_xy is not None and dig_valid is not None:
        d_dig = (xy_base - dig_xy[:, None, :]).norm(dim=-1)
        raw_dig = green & dig_valid[:, None] & (d_dig <= 0.048) & (exposed_lid | pocket_cover)
        max_dig_h = height.masked_fill(~raw_dig, -1e9).amax(dim=1, keepdim=True)
        dig_match = raw_dig & (exposed_lid | (height >= max_dig_h - 0.015))
    else:
        dig_match = torch.zeros(n, m, dtype=torch.bool)

    dig_active = dig_match.any(dim=1)
    any_lid = exposed_lid.any(dim=1)
    cand_new = pocket_cover & ~dig_active[:, None] & ~any_lid[:, None] & not_cleared
    clear_new = cand_new & (self_clear >= 0.55)
    cand_new = torch.where(clear_new.any(dim=1, keepdim=True), clear_new, cand_new)
    max_new_h = height.masked_fill(~cand_new, -1e9).amax(dim=1, keepdim=True)
    new_pocket_cover = cand_new & (height >= max_new_h - 0.015)

    has_structured = (exposed_lid | dig_match | new_pocket_cover).any(dim=1)
    highest_green = height.masked_fill(~green, -1e9).amax(dim=1, keepdim=True)
    fallback_top = green & ~has_structured[:, None] & (height >= highest_green - 0.008)

    search_prio = torch.zeros(n, m)
    search_prio = torch.where(fallback_top, torch.full_like(search_prio, 0.35), search_prio)
    search_prio = torch.where(new_pocket_cover, torch.full_like(search_prio, 0.60), search_prio)
    search_prio = torch.where(dig_match & ~exposed_lid, torch.full_like(search_prio, 0.80), search_prio)
    search_prio = torch.where(exposed_lid, torch.ones_like(search_prio), search_prio)
    search_prio = search_prio * (~seen)[:, None].float()

    # Peak-normalized [0, 1] top-down + opposing-post clearing priority.
    dp = red_info["delta_passage"]
    osg = red_info["one_side_gain"]
    dist_to_red = distances.masked_fill(~red[:, None, :], 1e9).amin(dim=2)
    near_red = green & (dist_to_red <= 0.075)
    outer_ring = green & ~near_red.any(dim=1, keepdim=True) & (dist_to_red <= 0.120)
    clear_pool = near_red | outer_ring
    local_top = height.masked_fill(~clear_pool, -1e9).amax(dim=1, keepdim=True)
    is_local_top = clear_pool & (height >= local_top - 0.012)
    red_z = height.masked_fill(~red, 0.0).amax(dim=1, keepdim=True)
    only_posts_left = local_top <= (red_z + 0.020)
    prox = 1.0 - dist_to_red.clamp(max=0.080) / 0.095

    tall_top_score = (0.55 + 0.30 * prox + 0.15 * self_clear) * is_local_top.float()
    tall_low_score = (0.15 * prox * self_clear) * (clear_pool & ~is_local_top).float()
    post_score = (
        clear_pool.float()
        * (
            0.40 * prox
            + 0.35 * dp.clamp(0.0, 1.0)
            + 0.15 * osg.clamp(0.0, 1.0)
            + 0.25 * self_clear
            - 0.25 * (overhead_m > 0.010).float()
        ).clamp(min=0.05)
    )
    raw_clear = torch.where(only_posts_left, post_score, tall_top_score + tall_low_score)
    raw_clear = torch.where(clear_pool, raw_clear, torch.zeros_like(raw_clear))
    max_clear = raw_clear.amax(dim=1, keepdim=True).clamp(min=1e-6)
    clear_prio = torch.where(
        raw_clear > 0.0,
        (raw_clear / max_clear).clamp(0.0, 1.0),
        torch.zeros_like(raw_clear),
    ) * (seen & ~exposed_world)[:, None].float()

    f_exposed_red = (red & exposed_world[:, None]).float()
    f_obstructed_red = (red & ~exposed_world[:, None]).float()

    # Shared negative-utility flag across all three phases.
    has_clear_pool = clear_pool.any(dim=1, keepdim=True)
    off_target_search = (~seen)[:, None] & green & has_structured[:, None] & ~exposed_lid & ~pocket_cover & ~dig_match
    off_target_clear = (seen & ~exposed_world)[:, None] & green & has_clear_pool & ~clear_pool
    off_target_open = (seen & exposed_world)[:, None] & green
    off_target_flag = (off_target_search | off_target_clear | off_target_open).float()

    # Slot-aligned transport distance (active during pocket search only, so clearing is undistracted).
    placed = (api.MAX_GREEN - obs["free_places"]).clamp(0, api.MAX_GREEN - 1)
    slots = api.PLACE_SLOTS
    s0 = slots[placed]
    s1 = slots[(placed + 1).clamp(max=api.MAX_GREEN - 1)]
    s2 = slots[(placed + 2).clamp(max=api.MAX_GREEN - 1)]
    if arm_xy is None:
        home_t = torch.tensor(HOME_XY, dtype=xy_base.dtype).expand(n, 2)
        prev_slot = slots[(placed - 1).clamp(min=0)]
        arm_xy = torch.where((placed == 0)[:, None], home_t, prev_slot)

    tray = torch.tensor(api.TRAY_CENTRE, dtype=xy_base.dtype)
    d_arm = (xy_base - arm_xy[:, None, :]).norm(dim=-1)
    d_s0 = (xy_base - s0[:, None, :]).norm(dim=-1)
    d_s1 = (xy_base - s1[:, None, :]).norm(dim=-1)
    d_s2 = (xy_base - s2[:, None, :]).norm(dim=-1)
    d_tray = (xy_base - tray[None, None, :]).norm(dim=-1)

    step_trip = torch.where(red, d_arm + d_tray, d_arm + d_s0) / 1.2
    pocket3_trip = (d_arm + 2.0 * d_s0 + 2.0 * d_s1 + d_s2) / 3.6
    trip_cost = torch.where(new_pocket_cover & ~seen[:, None], pocket3_trip, step_trip) * (~seen)[:, None].float()

    lid_or_frag = torch.where(
        exposed_lid,
        torch.ones(n, m),
        torch.where(green & (area < 0.00025), torch.full((n, m), -0.5), torch.zeros(n, m)),
    )

    feats = torch.cat(
        (
            rows,
            torch.stack(
                (
                    overhead_norm,
                    self_clear,
                    search_prio,
                    clear_prio,
                    f_exposed_red,
                    f_obstructed_red,
                    trip_cost,
                    lid_or_frag,
                    off_target_flag,
                ),
                dim=2,
            ),
        ),
        dim=2,
    )

    robot = torch.cat(
        (
            obs["joints"] / torch.pi,
            obs["gripper"][:, None] / api.GRIPPER_MAX_OPENING,
            obs["free_places"][:, None].float() / api.MAX_GREEN,
            seen.float()[:, None],
            exposed_world.float()[:, None],
        ),
        dim=1,
    )

    aux = dict(
        xy_base=xy_base,
        height=height,
        area=area,
        self_clear=self_clear,
        is_red=red,
        is_green=green,
        seen=seen,
        exposed=exposed_world,
        exposed_lid=exposed_lid,
        pocket_cover=pocket_cover,
        dig_match=dig_match,
        new_pocket_cover=new_pocket_cover,
        fallback_top=fallback_top,
        has_structured=has_structured,
        near_red=near_red,
        clear_pool=clear_pool,
        is_local_top=is_local_top,
        passage=red_info["passage"],
        delta_passage=dp,
        one_side_gain=osg,
        search_prio=search_prio,
        clear_prio=clear_prio,
        trip_cost=trip_cost,
        off_target_flag=off_target_flag,
    )
    return feats, mask, robot, aux
