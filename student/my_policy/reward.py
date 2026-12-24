"""Monotonic-Bellman, centered-time reward for my_policy v4."""
import torch

import api
import my_features

_IDX_COLLISION = api.OUTCOMES.index("collision_stop")
_IDX_EMPTY = api.OUTCOMES.index("empty_grasp")
_IDX_DROPPED = api.OUTCOMES.index("dropped")


def reward(before, actions, info, after):
    """Reward structured pocket excavation, top-down/post clearing, speed, and clean red delivery."""
    _, _, _, fb = my_features.build_features(before)
    _, _, _, fa = my_features.build_features(after)

    n = len(actions)
    m = before["candidates"].size(1)
    world = torch.arange(n, device=actions.device)
    row = actions.clamp(0, m - 1).long()
    valid = (actions >= 0) & (actions < m) & before["mask"][world, row]
    vf = valid.float()

    seen_before = fb["seen"]
    exposed_before = fb["exposed"]
    delivered = info["delivered"].bool()
    removed = info["removed"].bool()
    done = info["done"].bool()
    newly_revealed = info["newly_revealed"].bool()
    outcome = info["outcome"]
    step_time = info["step_time"].float()

    failed = ~(removed | delivered)
    is_collision = failed & (outcome == _IDX_COLLISION)
    is_empty = failed & (outcome == _IDX_EMPTY)
    is_dropped = failed & (outcome == _IDX_DROPPED)
    is_other_fail = failed & ~(is_collision | is_empty | is_dropped)

    sel_red = fb["is_red"][world, row] & valid
    sel_exposed_red = sel_red & exposed_before
    sel_obstructed_red = sel_red & ~exposed_before
    sel_exposed_lid = fb["exposed_lid"][world, row] & valid
    sel_pocket_cover = fb["pocket_cover"][world, row] & valid
    sel_fallback = fb["fallback_top"][world, row] & valid
    sel_low_loose = (~sel_exposed_lid) & (~sel_pocket_cover) & (~sel_fallback) & (~sel_red) & valid

    # Centered step-time term keeps monotonic phase values: V(SEARCH) ~ 15 < V(CLEAR) ~ 23 < V(OPEN) ~ 27.8.
    time_term = -0.06 * (step_time - 16.0).clamp(-6.0, 12.0)
    value = -0.2 + time_term

    # Delivery and episode end.
    value = value + 26.0 * delivered.float() + 2.0 * sel_exposed_red.float() * delivered.float()
    value = value - 14.0 * (done & ~delivered).float()

    # Outcome-specific failure penalties.
    value = value - 5.0 * is_collision.float()
    value = value - 5.0 * is_empty.float()
    value = value - 4.0 * is_dropped.float()
    value = value - 4.5 * is_other_fail.float()
    value = value - 4.0 * sel_obstructed_red.float() * failed.float()

    # Detect whether lifting a cover uncovered a fresh pocket lid underneath.
    pick_xy = fb["xy_base"][world, row]
    lid_before_near = (
        fb["exposed_lid"] & ((fb["xy_base"] - pick_xy[:, None, :]).norm(dim=-1) <= 0.055)
    ).any(dim=1)
    lid_after_near = (
        fa["exposed_lid"] & ((fa["xy_base"] - pick_xy[:, None, :]).norm(dim=-1) <= 0.055)
    ).any(dim=1)
    newly_exposed_lid = (~lid_before_near) & lid_after_near & valid

    # Search phase (red not yet seen).
    search_r = (
        2.4 * sel_exposed_lid.float()
        + 0.4 * (sel_pocket_cover & ~sel_exposed_lid).float()
        + 0.8 * newly_exposed_lid.float()
        + 0.4 * sel_fallback.float()
        - 3.5 * (sel_low_loose & fb["has_structured"]).float()
    )
    value = value + torch.where(~seen_before & removed, search_r, torch.zeros_like(value))
    value = value + 6.0 * newly_revealed.float()

    # Clearing phase (red visible, not yet exposed).
    sel_clear = fb["clear_prio"][world, row] * vf
    any_clear = (fb["clear_prio"] > 0.05).any(dim=1)
    delta_p = (fa["passage"] - fb["passage"]).clamp(min=0.0)
    newly_exp = fa["exposed"] & ~fb["exposed"]
    is_good_clear = sel_clear >= 0.45
    is_weak_clear = (sel_clear > 0.05) & (sel_clear < 0.45)
    is_far_clear = (sel_clear <= 0.05) & any_clear & (delta_p < 0.05)
    clear_r = (
        5.0 * newly_exp.float()
        + 4.0 * delta_p
        + 2.5 * sel_clear * is_good_clear.float()
        - 1.5 * is_weak_clear.float()
        - 5.0 * is_far_clear.float()
    )
    in_clear = seen_before & ~exposed_before & removed
    in_waste_green = seen_before & exposed_before & removed
    value = value + torch.where(in_clear, clear_r, torch.zeros_like(value))
    value = value - 4.5 * in_waste_green.float()

    return torch.where(info["active"].bool(), value, torch.zeros_like(value))
