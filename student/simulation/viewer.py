"""Interactive MuJoCo viewer for one evaluation scene or a grid of training scenes."""
from collections import deque
import copy
import math
import time

import mujoco as mj
import mujoco.viewer


class Window:
    def __init__(self, env, worlds, interval=0.1):
        self.sim, self.worlds, self.interval = env.sim, list(worlds), interval
        self.last = 0.0
        self.keys = deque()
        # Mouse perturbations, viewer settings and per-world colours stay on the display copy.
        self.model = copy.copy(self.sim.model)
        self.data = mj.MjData(self.model)
        self.perturb = mj.MjvPerturb()
        self.cubes = self.sim.cube_geoms.numpy()
        self.model.geom("floor").group = 5
        self.viewer = mujoco.viewer.launch_passive(
            self.model, self.data, key_callback=self._key, show_left_ui=False, show_right_ui=False)
        count = len(self.worlds)
        self.columns = min(range(1, count + 1), key=lambda c:
                           c * math.ceil(count / c) - count + abs(c / math.ceil(count / c) - 1.6))
        rows = math.ceil(count / self.columns)
        with self.viewer.lock():
            self.viewer.opt.sitegroup[:] = 0
            self.viewer.opt.geomgroup[5] = 1
            cam = self.viewer.cam
            cam.lookat[:] = (0.40 + (self.columns - 1)*0.95, -0.02 - (rows - 1)*0.875, 0.08)
            cam.distance, cam.azimuth, cam.elevation = (1.95, 135, -40) if count == 1 else (
                max(self.columns * 1.75, rows * 2.3) + 0.4, 90, -52)
        self.update(force=True)

    def _key(self, code):
        if 0 <= code < 128:
            self.keys.append(chr(code).lower())

    def take_keys(self):
        keys = []
        while self.keys:
            keys.append(self.keys.popleft())
        if not self.viewer.is_running():
            keys.append("close")
        return keys

    def update(self, texts=None, force=False):
        now = time.perf_counter()
        if not self.viewer.is_running() or (not force and now - self.last < self.interval):
            return
        self.last = now
        sim, model = self.sim, self.model
        with self.viewer.lock():
            first = self.worlds[0]
            self.data.qpos[:] = sim.qpos[first].numpy()
            self.data.time = sim.seconds(first)
            model.geom_rgba[self.cubes] = sim.geom_rgba[first].numpy()[self.cubes]
            mj.mj_forward(model, self.data)
            # The native viewer draws the first world. Add other worlds to its user scene.
            drawn = self.viewer.user_scn
            drawn.ngeom = 0
            option = copy.copy(self.viewer.opt)
            option.geomgroup[5] = 0
            for number, world in enumerate(self.worlds[1:], 1):
                start = drawn.ngeom
                mj.mjv_addGeoms(model, sim.world_data[world], option, self.perturb, mj.mjtCatBit.mjCAT_ALL, drawn)
                for geom in drawn.geoms[start:drawn.ngeom]:
                    geom.pos[0] += (number % self.columns) * 1.9
                    geom.pos[1] -= (number // self.columns) * 1.75
                    if geom.objtype == mj.mjtObj.mjOBJ_GEOM and sim.geom_cube[geom.objid] >= 0:
                        geom.rgba[:] = sim.geom_rgba[world, geom.objid].numpy()
        if texts:
            self.viewer.set_texts((None, None, "\n".join(texts), None))
        self.viewer.sync()

    def close(self):
        self.viewer.close()
        # The native viewer releases the model on its render thread after close() returns.
        while self.viewer.m is not None:
            time.sleep(0.01)


def counters(seconds, picks, collisions, empty_grasps):
    """Format the shared MuJoCo window overlay."""
    minutes, rest = divmod(int(seconds), 60)
    return (f"Time  {minutes:02d}:{rest:02d}", f"Picks  {int(picks)}",
            f"Collisions  {int(collisions)}", f"Empty grasps  {int(empty_grasps)}")


class Quit(Exception):
    pass


class Viewer:
    """Draws the single world, paced to the requested speed."""

    def __init__(self, env, speed):
        self.speed = speed
        self.paused = False
        self.window = Window(env, [0], interval=0.03)
        self.begin_episode(env)

    def begin_episode(self, env):
        self.picks = 0
        self.mark = None
        self.empty_grasps_at_start = int(env.controller.empty_grasps[0])

    def texts(self, env):
        empty_grasps = int(env.controller.empty_grasps[0]) - self.empty_grasps_at_start
        return counters(float(env.controller.time[0]), self.picks, int(env.live_collisions()[0]), empty_grasps)

    def frame(self, env):
        self.window.update(self.texts(env))
        self.keys()
        while self.paused:
            self.window.update(self.texts(env))
            self.keys()
            time.sleep(0.03)
            self.mark = None
        if self.speed > 0 and not bool(env.building[0]):
            simulated = env.sim.seconds(0)
            now = time.perf_counter()
            if self.mark is None:
                self.mark = (now, simulated)
            delay = self.mark[0] + (simulated - self.mark[1]) / self.speed - now
            if delay > 0:
                time.sleep(min(delay, 0.2))
            elif delay < -0.5:
                self.mark = None
        else:
            self.mark = None

    def keys(self):
        for key in self.window.take_keys():
            if key in ("q", "close"):
                raise Quit
            if key == "p":
                self.paused = not self.paused

    def wait_until_closed(self):
        while True:
            self.window.update(force=True)
            self.keys()
            time.sleep(0.05)
