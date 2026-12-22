"""Train your policy: many scenes are simulated side by side (8 by default) and learned from.

    python train.py --envs 8 --steps 300 --seed 0 --window

Keys in the terminal: v shows or hides the window, p pauses, q stops and saves.
Where the red cube hides depends on the start time; --seed only fixes the network
initialisation and exploration.
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

from environment import CubeSearchEnv
from simulation.policy_loader import create_policy, default_checkpoint, load_module, load_policy_class
from simulation.viewer import Window, counters


def pressed_keys():
    """Single keys typed in the terminal while training runs."""
    if sys.platform != "win32":
        import select
        if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
            return list(sys.stdin.readline().strip().lower()[:1])
        return []
    import msvcrt
    keys = []
    while msvcrt.kbhit():
        keys.append(msvcrt.getwch().lower())
    return keys


class Monitor:
    """Keeps the optional window, the keyboard and the totals shown on the picture."""

    def __init__(self, args, env):
        self.args, self.env = args, env
        self.window = None
        self.paused = self.stopped = False
        self.started = time.time()
        self.picks = self.collisions = self.seen_collisions = 0

    def totals(self):
        live = int(self.env.live_collisions().sum()) - self.seen_collisions
        return counters(time.time() - self.started, self.picks, self.collisions + max(live, 0),
                        self.env.controller.empty_grasps.sum())

    def frame(self, env):
        """Called during the physics: serve the keyboard and the window."""
        self.handle()
        while self.paused and not self.stopped:
            self.handle()
            time.sleep(0.05)
        if self.window:
            self.window.update(self.totals())

    def handle(self):
        keys = pressed_keys()
        if self.window:
            keys += ["v" if k == "close" else k for k in self.window.take_keys()]
        for key in keys:
            if key == "q":
                self.stopped = True
            elif key == "p":
                self.paused = not self.paused
            elif key == "v":
                if self.window:
                    self.window.close()
                    self.window = None
                else:
                    self.open()

    def open(self):
        try:
            worlds = range(min(self.args.show, self.args.envs))
            # Drawing takes time away from training: a few scenes deserve a smooth picture,
            # many only an occasional one.
            self.window = Window(self.env, worlds, interval=0.1 if len(worlds) <= 16 else 0.5)
        except Exception as exc:  # no desktop: keep training without a picture
            print(f"Cannot open a window ({type(exc).__name__}: {exc}); training continues.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", default="my_policy", help="policy folder")
    parser.add_argument("--envs", type=int, default=8, help="scenes trained side by side")
    parser.add_argument("--steps", type=int, default=300, help="rounds; in each round every scene picks once")
    parser.add_argument("--seed", type=int, default=0, help="seed for network initialisation and exploration")
    parser.add_argument("--weights", type=Path, help="continue from saved weights")
    parser.add_argument("--visible-warmup", type=int, default=0, help="optional initial rounds with visible practice targets; default 0")
    parser.add_argument("--out", type=Path, help="output checkpoint (baseline: runs/baseline.pt; other policies: runs/policy.pt)")
    parser.add_argument("--window", action="store_true", help="open the training window at the start")
    parser.add_argument("--show", type=int, default=8, help="scenes shown in the window")
    args = parser.parse_args()
    if args.out is None:
        args.out = default_checkpoint(args.policy)
    if min(args.envs, args.steps, args.show) < 1 or args.seed < 0:
        parser.error("--envs, --steps and --show must be positive and --seed must not be negative")
    warmup = args.visible_warmup
    if not 0 <= warmup < args.steps:
        parser.error("--visible-warmup must leave at least one hidden-target round")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed % 2 ** 32)
    policy_class = load_policy_class(args.policy)
    if not hasattr(policy_class, "learn"):
        parser.error(f"{args.policy} has no learn method, so it cannot be trained")
    reward = load_module(args.policy, "reward").reward
    env = CubeSearchEnv(args.envs)
    monitor = Monitor(args, env)
    env.frame_hook = monitor.frame
    policy = create_policy(policy_class, args.envs, args.weights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.window:
        monitor.open()

    env.visible_training_start = warmup > 0
    obs = env.reset()
    reset = getattr(policy, "reset", None)       # optional: a policy may clear the memory of some scenes
    if reset:
        reset(torch.ones(args.envs, dtype=torch.bool))
    monitor.started = time.time()
    episodes = 0
    recent = []
    try:
        for step in range(1, args.steps + 1):
            if warmup and step == warmup + 1:
                env.visible_training_start = False
                obs = env.reset()
                if reset:
                    reset(torch.ones(args.envs, dtype=torch.bool))
                recent.clear()
                print("Visible-target warm-up finished; every new mound starts with red hidden.", flush=True)
            actions = torch.as_tensor(policy.act(obs, explore=True))
            red_rows = obs["candidates"][..., -1] > 0.5
            index = actions.clamp(0, red_rows.size(1) - 1)
            selected_red = ((actions >= 0) & (actions < red_rows.size(1))
                            & (red_rows & obs["mask"]).gather(1, index[:, None]).squeeze(1))
            following, info = env.step(actions)
            rewards = reward(obs, actions, info["observed"], following)
            if rewards.shape != actions.shape or not torch.isfinite(rewards).all():
                raise ValueError("reward() must return one finite scalar per scene")
            # A scene that is building a new mound did not pick in this round and is not learned from.
            used = info["active"]
            select = lambda values: {key: value[used] for key, value in values.items()}
            policy.learn(select(obs), actions[used], rewards[used], select(following), info["done"][used])
            if reset and bool(info["done"].any()):
                reset(info["done"])
            obs = following
            monitor.picks += int(used.sum())
            monitor.collisions += int(info["step_collisions"].sum())
            monitor.seen_collisions = int(env.collisions.sum())
            done = info["done"]
            episodes += int(done.sum())
            recent += info["delivered"][done].tolist()
            recent = recent[-200:]
            rate = f"{100 * sum(recent) / len(recent):.0f}%" if recent else "-"
            elapsed = time.time() - monitor.started
            loss = f"loss {policy.loss:.4f}  " if hasattr(policy, "loss") else ""
            print(f"round {step}/{args.steps}  episodes {episodes}  recent delivery rate {rate}  "
                  f"red attempts {int((used & selected_red).sum())} delivered {int(info['delivered'].sum())}  "
                  f"mean reward {float(rewards.mean()):+.2f}  {loss}{monitor.picks / elapsed:.1f} picks/s", flush=True)
            if monitor.stopped:
                break
            if step % 10 == 0 and step < args.steps:
                policy.save(args.out)
    except KeyboardInterrupt:
        pass
    finally:
        policy.save(args.out)
        print(f"Weights saved to {args.out}")
        if monitor.window:
            monitor.window.close()
        env.close()


if __name__ == "__main__":
    main()
