"""Learn to remove the top layer, clear space around a visible target, then deliver it."""
import torch

from baseline.observation import search_features


def reward(before, actions, info, after):
    features = search_features(before)
    world = torch.arange(len(actions))
    row = actions.clamp(0, features.size(1)-1)
    valid = (actions >= 0) & (actions < features.size(1)) & before["mask"][world, row]
    top, local, exposed, obstructed = (features[world, row] * valid[:, None]).T
    seen = (before["candidates"][..., 5] > 0.5).any(1)
    clear = features[..., 2].any(1)
    removed = info["removed"]
    failed = ~(removed | info["delivered"])
    value = -1.0 - 2.0*failed.float()
    value += removed * torch.where(~seen, 4*top - 2, torch.where(clear, -2., 6*local - 2))
    value += 2*info["newly_revealed"].float()
    value -= 5*obstructed*failed
    value += 22*info["delivered"].float() + 2*exposed*info["delivered"]
    value -= 10*(info["done"] & ~info["delivered"]).float()
    return torch.where(info["active"], value, 0.)
