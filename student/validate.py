"""Watch a trained policy play episodes in a window.

    python train.py --policy baseline
    python validate.py
    python validate.py --policy my_policy --weights runs/policy.pt --episodes 3

Keys in the window: p pauses, q quits.  Where the red cube hides depends on the start
time, so every run is different.
"""
import argparse
from pathlib import Path

import torch

from environment import CubeSearchEnv
from simulation.policy_loader import create_policy, default_checkpoint, load_policy_class
from simulation.viewer import Quit, Viewer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", default="baseline", help="policy folder")
    parser.add_argument("--weights", type=Path, help="trained checkpoint (baseline: runs/baseline.pt; other policies: runs/policy.pt)")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--speed", type=float, default=2.0, help="highest playback speed; 0 means no limit")
    parser.add_argument("--exit-when-done", action="store_true", help="close the window after the last episode")
    args = parser.parse_args()
    if args.episodes < 1 or args.speed < 0:
        parser.error("--episodes must be positive and --speed must not be negative")
    weights = args.weights or default_checkpoint(args.policy)
    if not weights.is_file():
        parser.error(f'Checkpoint not found: {weights}. Train first with '
                     f'python train.py --policy "{args.policy}" --out "{weights}"')

    policy = create_policy(load_policy_class(args.policy), 1, weights)
    if getattr(policy, "updates", None) == 0:
        parser.error(f"No training updates in {weights}. Run train.py before validation.")
    print(f"Loaded weights: {weights.resolve()}", flush=True)
    env = CubeSearchEnv(1, auto_reset=False)
    viewer = Viewer(env, args.speed)
    env.frame_hook = viewer.frame
    try:
        for episode in range(1, args.episodes + 1):
            viewer.begin_episode(env)
            obs = env.reset()
            if hasattr(policy, "reset"):
                policy.reset(torch.ones(1, dtype=torch.bool))
            while True:
                with torch.no_grad():
                    actions = torch.as_tensor(policy.act(obs))
                viewer.picks += 1
                obs, info = env.step(actions)
                viewer.window.update(viewer.texts(env), force=True)
                if bool(info["done"][0]):
                    break
            result = "red cube delivered" if bool(info["delivered"][0]) else "red cube not delivered"
            print(f"Episode {episode}: {result}; picks {int(info['picks'][0])}, simulated time "
                  f"{float(info['time'][0]):.1f} s, collisions {int(info['collisions'][0])}", flush=True)
        if not args.exit_when_done:
            viewer.wait_until_closed()
    except Quit:
        pass
    finally:
        env.frame_hook = None
        viewer.window.close()
        env.close()


if __name__ == "__main__":
    main()
