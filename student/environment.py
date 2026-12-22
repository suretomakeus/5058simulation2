"""RGB-D observations, grasp actions, episodes and rewards for the hidden-cube task.

    env = CubeSearchEnv(num_envs=8)
    obs = env.reset()
    obs, info = env.step(policy.act(obs))

Public candidate regions come from RGB-D. Only after the policy chooses a row does the
executor use its private pixel-to-entity image and the selected cube's pose.

Mound layouts and the red cube's place come from the clock unless seeds are supplied.
"""
import os
import time

import numpy as np
import torch

import api
from api import (CHANNELS, CONTROL_PERIOD, MAX_GREEN,
                 MAX_PICKS, MOUND_RADIUS, OUTCOMES, PLAN_REASONS, POSITION_SCALE)
from simulation import scene
from simulation.camera import Camera
from simulation.candidates import candidates_from_rgbd
from simulation.executor import CLOSE, IDLE, LIFT, PickController
from simulation.grasp_poses import ranked_grasps
from simulation.planner import Plan, plan_grasp, quat_to_matrix
# Older course scripts import the loader functions from environment.
from simulation.policy_loader import check_policy_folder, create_policy, load_module, load_policy_class


MIN_PIXELS = 4
DROP_INTERVAL = 0.16             # seconds between the groups of a falling mound
DROP_CLEARANCE = 0.065           # each group starts this far above the cubes already dropped
SETTLE_LIMIT = 3.8               # seconds before a mound is accepted as settled
CONTROL_STEPS = round(CONTROL_PERIOD / scene.TIMESTEP)
STEP_LIMIT = 120.0               # simulated seconds one pick may take at most
QUIET_SPEED = 0.03               # m/s; below this a pile counts as at rest
RETRY_DISTANCE = 0.014           # suppress the failed patch while keeping adjacent blockers selectable
RETRY_CLEARANCE = 0.0025         # additional obstacle clearance after an actual failed approach or grip
CLEARED_DISTANCE = 0.07          # ... until a cube is removed this close to that point
COLLISION_FORCE = 1.0            # newtons that make a robot-cube touch count as a collision
COLLISION_QUIET = 0.10           # seconds apart before the same cube counts again
GRIP_FORCE = 1.0                 # newtons each side presses on the cube between the fingers


def clock_seeds():
    """An unpredictable seed for the next scene: time of day plus operating-system randomness."""
    return (time.time_ns() ^ int.from_bytes(os.urandom(8), "little")) % (2 ** 63)


class CubeSearchEnv:
    def __init__(self, num_envs=1, seed_source=clock_seeds, frame_hook=None, auto_reset=True):
        self.sim = scene.Simulation(num_envs)
        self.num_envs = num_envs
        self.controller = PickController(self.sim)
        self.camera = Camera(self.sim)
        self.seed_source = seed_source
        self.visible_training_start = False
        self.frame_hook = frame_hook                  # serves a window and the keyboard during the physics
        self.auto_reset = auto_reset

        def zeros(*shape, kind=torch.float32):
            return torch.zeros((num_envs, *shape), dtype=kind)

        self.red = zeros(kind=torch.long)
        self.picks = zeros(kind=torch.long)
        self.revealed = zeros(kind=torch.bool)
        self.fell = zeros(kind=torch.bool)
        self.pending = zeros(kind=torch.bool)         # finished episodes awaiting a new mound
        self.building = zeros(kind=torch.bool)
        self.build_clock = zeros()
        self.group = zeros(scene.CUBES, kind=torch.long)
        self.drop_pose = zeros(scene.CUBES, 7)
        # A mound that is not being worked on is held still, so it cannot creep between picks.
        self.frozen = zeros(kind=torch.bool)
        self.held_pose = zeros(scene.CUBES, 7)
        self.rest_clock = zeros()
        self.failed_points = [[] for _ in range(num_envs)]      # table positions of failed grasps
        self.failed_grasps = [set() for _ in range(num_envs)]   # private executor history for selected entities
        self.selected_cube = torch.full((num_envs,), -1, dtype=torch.long)
        self.rgb = zeros(*scene.CAMERA_SIZE, 3)                 # the pictures of the last observation
        self.depth = zeros(*scene.CAMERA_SIZE)
        # the referee's bookkeeping
        self.held = torch.full((num_envs,), -1)                 # cube between the fingers during this pick
        self.touches = zeros(scene.CUBES, kind=torch.long)      # robot-cube collisions during this pick
        self.last_touch = torch.full((num_envs, scene.CUBES), -1e3)
        self.collisions = zeros(kind=torch.long)                # finished picks of this episode
        self.generators = [None] * num_envs
        self.green = torch.tensor(scene.GREEN)
        self.red_colour = torch.tensor(scene.RED)
        self.heap = torch.tensor(scene.HEAP, dtype=torch.float32)
        self.waiting_pose = torch.zeros(scene.CUBES, 7)   # far away until released
        number = torch.arange(scene.CUBES)
        self.waiting_pose[:, 0] = 3.0 + 0.2 * (number % 10)
        self.waiting_pose[:, 1] = 3.0 + 0.2 * (number // 10)
        self.waiting_pose[:, 2] = 0.5
        self.waiting_pose[:, 3] = 1.0

    # ------------------------------------------------------------------ building a new mound
    def _start_episode(self, worlds, new_seed=True):
        """Clear the given worlds and begin dropping a new random mound into each.

        A mound that has to be dropped again continues its world's own random stream, so
        one seed always leads to the same scene, whatever happens in the other worlds.
        """
        sim = self.sim
        self.controller.reset(worlds)
        plans = []
        for world in worlds.tolist():
            if new_seed:
                self.generators[world] = np.random.default_rng(self.seed_source())
            plans.append(scene.release_plan(self.generators[world]))
        self.drop_pose[worlds] = torch.as_tensor(np.stack([p for p, _ in plans]))
        self.group[worlds] = torch.as_tensor(np.stack([g for _, g in plans]))
        sim.cube_pose[worlds] = self.waiting_pose
        sim.cube_velocity[worlds] = 0
        sim.geom_rgba[worlds[:, None], sim.cube_geoms[None]] = self.green
        self.building[worlds] = True
        self.frozen[worlds] = False
        self.build_clock[worlds] = 0
        self.picks[worlds] = 0
        self.revealed[worlds] = False
        self.fell[worlds] = False
        self.collisions[worlds] = 0
        self.touches[worlds] = 0
        self.last_touch[worlds] = -1e3
        self.held[worlds] = -1
        for world in worlds.tolist():
            self.failed_points[world] = []
            self.failed_grasps[world].clear()

    def _build_tick(self):
        """Release the next group of cubes and keep the waiting ones out of the way."""
        pose, velocity = self.sim.cube_pose, self.sim.cube_velocity
        before = torch.floor((self.build_clock - CONTROL_PERIOD) / DROP_INTERVAL).long()
        now = torch.floor(self.build_clock / DROP_INTERVAL).long()
        releasing = self.building & (now > before) & (now < len(scene.GROUPS))
        released = releasing[:, None] & (self.group == now[:, None])
        waiting = self.building[:, None] & (self.group > now[:, None])
        top = torch.where(self.group < now[:, None], pose[..., 2], 0.0).amax(dim=1)
        start = self.drop_pose.clone()
        above = (top + DROP_CLEARANCE).clamp(0.04, 0.32)[:, None]
        # The pockets (group 0) are set down at their own height, everything else falls on them.
        start[..., 2] = torch.where(self.group == 0, start[..., 2], above)
        pose[:] = torch.where(released[..., None], start, pose)
        pose[:] = torch.where(waiting[..., None], self.waiting_pose.expand_as(pose), pose)
        velocity[:] = torch.where((released | waiting)[..., None], 0.0, velocity)
        self.build_clock += torch.where(self.building, CONTROL_PERIOD, 0.0)

    def _finish_mounds(self):
        """Accept settled mounds: hide the red cube in them and hold them still.

        A scored start has at least three possible targets. Each is invisible in the real
        camera and has three other cubes in front of every pixel ray through its silhouette.
        The private draw takes place after the pile has settled.
        """
        sim = self.sim
        dropped = DROP_INTERVAL * len(scene.GROUPS)
        speed = sim.cube_velocity[..., :3].norm(dim=-1).amax(dim=1)
        ready = self.building & (self.build_clock > dropped + 0.4) & (
            (speed < QUIET_SPEED) | (self.build_clock > SETTLE_LIMIT))
        if not bool(ready.any()):
            return
        pose = sim.cube_pose
        sim.forward()
        # A mound is also dropped again if a cube rolled off the table.
        usable = ready & (pose[..., 2] > -0.02).all(dim=1)
        for world in usable.nonzero().flatten().tolist():
            image = self.camera.entity_image(world)
            count = np.bincount(image.ravel() + 1, minlength=scene.CUBES + 1)[1:]
            options = np.flatnonzero(count[:scene.POCKETS] == 0)
            centres = pose[world, :, :3].numpy()
            axes = quat_to_matrix(pose[world, :, 3:]).numpy()
            options = [cube for cube in options if scene.cover_depth(centres, axes, cube) >= scene.COVER_LAYERS]
            if len(options) < 3:
                usable[world] = False
                continue
            red = int(options[self.generators[world].integers(len(options))])
            if self.visible_training_start:
                # Curriculum only. Alternate visible loose cubes and the small target
                # resting on clear tabletop. All subsequent grasps use normal physics.
                rng = self.generators[world]
                loose = np.flatnonzero((count >= 30) &
                                       (np.arange(scene.CUBES) >= 6 * scene.POCKETS))
                if len(loose) and rng.random() < 0.5:
                    red = int(rng.choice(loose))
                else:
                    angle = rng.uniform(-np.pi, np.pi, 48)
                    radius = 0.19 * np.sqrt(rng.uniform(0.05, 1., 48))
                    sites = self.heap.numpy() + np.stack((np.cos(angle), np.sin(angle)), 1)*radius[:, None]
                    clearance = np.linalg.norm(sites[:, None] - pose[world, :, :2].numpy(), axis=2).min(1)
                    site = sites[clearance.argmax()]
                    pose[world, red] = torch.tensor([*site, float(sim.cube_half[red])+0.0004, 1., 0., 0., 0.])
                    sim.cube_velocity[world, red] = 0
            self.red[world] = red
            sim.geom_rgba[world, sim.cube_geoms[red]] = self.red_colour
        self.building &= ~usable
        self._freeze(usable)
        again = ready & ~usable
        if bool(again.any()):
            self._start_episode(again.nonzero().flatten(), new_seed=False)

    def _freeze(self, worlds):
        self.held_pose = torch.where(worlds[:, None, None], self.sim.cube_pose, self.held_pose)
        self.frozen |= worlds

    # ------------------------------------------------------------------ running the physics
    def _run(self):
        """Advance until every arm is at rest and every mound is built and still."""
        sim, controller = self.sim, self.controller
        limit = int(STEP_LIMIT / CONTROL_PERIOD)
        ticks = 0
        self.rest_clock[:] = 0
        while True:
            busy = controller.phase != IDLE
            settling = ~busy & ~self.building & ~self.frozen
            if not bool((busy | self.building | settling).any()):
                return
            if bool(self.building.any()):
                self._build_tick()
            controller.update()
            sim.step(CONTROL_STEPS)
            if self.frame_hook:
                self.frame_hook(self)
            contacts = sim.contacts()
            self._watch(contacts)
            controller.after_physics(contacts)
            pose, velocity = sim.cube_pose, sim.cube_velocity
            pose[:] = torch.where(self.frozen[:, None, None], self.held_pose, pose)
            velocity[:] = torch.where(self.frozen[:, None, None], 0.0, velocity)
            self.fell |= ~self.building & (pose[..., 2] < -0.03).any(dim=1)
            self.rest_clock += torch.where(settling, CONTROL_PERIOD, 0.0)
            speed = velocity[..., :3].norm(dim=-1).amax(dim=1)
            quiet = settling & ((speed < QUIET_SPEED) | (self.rest_clock > 1.0))
            self._freeze(quiet)
            ticks += 1
            if ticks % 4 == 0 and bool(self.building.any()):
                self._finish_mounds()
            if ticks % limit == 0:                    # a stuck arm ends its pick
                controller.reset_arm(controller.phase != IDLE)

    # ------------------------------------------------------------------ observations (RGB-D and robot state)
    def _observe(self):
        self.sim.forward()
        rgb, depth, cube = self.camera.render()
        rows, pixels, labels = zip(*(candidates_from_rgbd(image, distance)
                                      for image, distance in zip(rgb, depth)))
        rows, pixels = torch.stack(rows), torch.stack(pixels)
        self.rgb, self.depth = rgb, depth
        self._cube_image, self._pixels = cube, pixels
        visible = pixels[..., 0] >= 0
        red = (rows[..., CHANNELS.index("is_red")] > 0.5) & visible
        self.revealed |= red.any(dim=1)
        mask = visible.clone()
        xy = self.heap + rows[..., :2] * POSITION_SCALE
        for world, points in enumerate(self.failed_points):
            if points:
                distances = torch.cdist(xy[world], torch.stack(points))
                # If all patches have been tried, revisit the least recent one first.
                for start in range(len(points)):
                    fresh = visible[world] & (distances[:, start:].amin(dim=1) >= RETRY_DISTANCE)
                    if fresh.any():
                        mask[world] = fresh
                        break
        mask |= red & (self.controller.placed >= MAX_GREEN)[:, None]
        self._mask = mask.clone()
        return dict(candidates=rows, pixels=pixels.clone(), mask=mask, ready=~self.pending,
                    free_places=(MAX_GREEN - self.controller.placed).clamp(min=0),
                    joints=self.sim.qpos[:, self.sim.arm_qpos], gripper=self.controller.pad_gap(),
                    rgb=self.rgb.clone(), depth=self.depth.clone(), labels=torch.stack(labels))

    @staticmethod
    def _red_like(rgb):
        return (rgb[..., 0] > 1.35 * rgb[..., 1]) & (rgb[..., 0] > 1.35 * rgb[..., 2])

    def _seen_at(self, world, position):
        """What the last pictures show where a grasp point projects: (looks red, surface height or None)."""
        K, T = api.CAMERA_K, api.T_BASE_CAMERA
        in_camera = T[:3, :3].T @ (position.double() - T[:3, 3])
        if float(in_camera[2]) <= 0:
            return False, None
        u, v = (K @ (in_camera / in_camera[2]))[:2].tolist()
        col, row = round(u), round(v)
        height, width = self.depth.shape[1:]
        if not (0 <= col < width and 0 <= row < height):
            return False, None
        window = self.rgb[world, max(row - 3, 0):row + 4, max(col - 3, 0):col + 4]
        red = int(self._red_like(window).sum()) >= 8
        distance = float(self.depth[world, row, col])
        surface = api.CAMERA_POSITION[2] - distance if 0 < distance < api.DEPTH_LIMIT - 1e-3 else None
        return red, surface

    # ------------------------------------------------------------------ the referee (uses simulator truth)
    def _watch(self, contacts):
        """Note which cube is between the fingers and which cubes the robot touches."""
        sim, controller = self.sim, self.controller
        n, cubes = self.num_envs, scene.CUBES
        world, geoms, force = contacts
        first, second = geoms[:, 0], geoms[:, 1]
        robot_first = sim.geom_is_robot[first]
        cube = sim.geom_cube[torch.where(robot_first, second, first)]
        touching = (robot_first ^ sim.geom_is_robot[second]) & (cube >= 0) & (force >= 0)
        side = sim.geom_pad[torch.where(robot_first, first, second)[touching]]
        w, c, f = world[touching], cube[touching], force[touching]

        pads = torch.zeros(n * cubes * 2)
        pinching = (side >= 0) & (f > GRIP_FORCE)
        pads.index_add_(0, (w * cubes + c)[pinching] * 2 + side[pinching], f[pinching])
        pads = pads.view(n, cubes, 2)
        both = torch.where(pads.amin(dim=-1) > 0, pads.sum(dim=-1), 0.0)
        holding = ((controller.phase == CLOSE) | (controller.phase == LIFT)) & (both.amax(dim=1) > 0)
        self.held = torch.where(holding, both.argmax(dim=1), self.held)

        hard = (f >= COLLISION_FORCE) & (controller.phase[w] != IDLE)
        if hard.any():
            key = torch.unique((w * cubes + c)[hard])
            kw, kc = key // cubes, key % cubes
            now = controller.time[kw]
            fresh = now - self.last_touch[kw, kc] > COLLISION_QUIET
            self.touches[kw[fresh], kc[fresh]] += 1
            self.last_touch[kw, kc] = now

    def _pick_collisions(self):
        """Collisions of the pick under way: every cube touched except the one being held."""
        own = self.touches[torch.arange(self.num_envs), self.held.clamp(min=0)]
        return self.touches.sum(dim=1) - torch.where(self.held >= 0, own, 0)

    def live_collisions(self):
        """(N,) collisions of the current episode, including the pick under way (for the windows)."""
        return self.collisions + self._pick_collisions()

    def _off_mound(self, world, cube):
        return float((self.sim.cube_pose[world, cube, :2] - self.heap).norm()) > MOUND_RADIUS

    def _on_table(self, world, cube):
        return float(self.sim.cube_pose[world, cube, 2]) > -0.03

    def _in_tray(self, world, cube):
        """Resting entirely inside the tray."""
        pose = self.sim.cube_pose[world, cube]
        extent = quat_to_matrix(pose[3:7]).abs().sum(dim=-1) * self.sim.cube_half[cube]
        inside = bool(((pose[:2] - torch.tensor(api.TRAY_CENTRE)).abs() + extent[:2]
                       <= torch.tensor(api.TRAY_HALF) + 0.003).all())
        return inside and abs(float(pose[2] - extent[2]) - api.TRAY_FLOOR) < 0.009

    # ------------------------------------------------------------------ the public interface
    def reset(self):
        """Start a fresh episode in every world."""
        self.pending[:] = False
        self._start_episode(torch.arange(self.num_envs))
        self._run()
        return self._observe()

    def _read_action(self, action):
        n = self.num_envs
        if "position" not in action or "rotation" not in action:
            raise ValueError("The action must be a dictionary with position (N, 3) and rotation (N, 3, 3)")
        position, rotation = (torch.as_tensor(action[key]).detach().cpu().float() for key in ("position", "rotation"))
        if position.shape != (n, 3) or rotation.shape != (n, 3, 3):
            raise ValueError(f"Expected position ({n}, 3) and rotation ({n}, 3, 3), got "
                             f"{tuple(position.shape)} and {tuple(rotation.shape)}")
        return position, rotation

    def _resolve_rows(self, action):
        rows = torch.as_tensor(action).detach().cpu()
        if rows.ndim == 0 and self.num_envs == 1:
            rows = rows[None]
        if rows.shape != (self.num_envs,) or rows.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected one integer candidate row per scene")
        plans = [Plan(False, "invalid_position") for _ in range(self.num_envs)]
        red = torch.zeros(self.num_envs, dtype=torch.bool)
        surface = torch.zeros(self.num_envs)
        observed_xy = torch.full((self.num_envs, 2), float("nan"))
        self.selected_cube.fill_(-1)
        for world, row in enumerate(rows.tolist()):
            if self.pending[world] or not 0 <= row < self._mask.size(1) or not self._mask[world, row]:
                continue
            u, v = self._pixels[world, row].tolist()
            d = self.depth[world, v, u]
            observed_xy[world] = self.heap + torch.stack(((u - api.CAMERA_K[0, 2]) * d,
                                                          (api.CAMERA_K[1, 2] - v) * d)) / self.camera.focal
            red[world] = self._red_like(self.rgb[world, v, u])
            cube = int(self._cube_image[world, v, u])
            if cube < 0:
                continue
            self.selected_cube[world] = cube
            poses = self.sim.cube_pose[world]
            axes = quat_to_matrix(poses[:, 3:])
            buffer = RETRY_CLEARANCE if cube in self.failed_grasps[world] else 0.
            choices, surface[world] = ranked_grasps(poses[:, :3].numpy(), axes.numpy(), self.sim.cube_half.numpy(),
                                                     cube, neighbour_buffer=buffer)
            # The open pad corners clear the highest cube before the final, slanted segment begins.
            entry_height = float((poses[:, 2] + axes[:, 2].abs().sum(1) * self.sim.cube_half).max()) + 0.04
            plans[world] = Plan(False, "blocked_approach")
            start_joints = self.sim.qpos[world, self.sim.arm_qpos]
            for point, rotation, opening in choices:
                plan = plan_grasp(point, rotation, self.controller.arm, start_joints)
                if not plan.ok and rotation[2, 2] > -0.96 and entry_height < api.SAFE_HEIGHT:
                    plan = plan_grasp(point, rotation, self.controller.arm, start_joints,
                                      entry_height=entry_height)
                plans[world] = plan
                if plan.ok:
                    plan.opening = opening
                    break
        return plans, red, surface, observed_xy

    def step(self, action):
        """One pick in every world that has a mound ready.

        action: (N,) integer candidate rows, or an explicit TCP pose dictionary.
        info:   per-world tensors describing this pick and the episode so far.
                info["active"] marks the worlds whose action was used. A world that finished on
                the previous call builds its next mound during this call instead of picking
                (with auto_reset=False it stays finished until reset()).
        """
        by_row = not isinstance(action, dict)
        if by_row:
            row_plans, selected_red, selected_surface, observed_xy = self._resolve_rows(action)
        else:
            position, rotation = self._read_action(action)
            observed_xy = position[:, :2]
        sim, controller = self.sim, self.controller
        n = self.num_envs
        restarting = self.pending & self.auto_reset
        if bool(restarting.any()):
            self.pending &= ~restarting
            self._start_episode(restarting.nonzero().flatten())
        active = ~self.building & ~self.pending

        plans, plan_reason = {}, torch.zeros(n, dtype=torch.long)
        outcome = torch.zeros(n, dtype=torch.long)
        to_tray, surface = torch.zeros(n, dtype=torch.bool), torch.zeros(n)
        for world in active.nonzero().flatten().tolist():
            plan = row_plans[world] if by_row else plan_grasp(
                position[world], rotation[world], controller.arm, sim.qpos[world, sim.arm_qpos])
            plan_reason[world] = PLAN_REASONS.index(plan.reason)
            if not plan.ok:
                invalid = plan.reason.startswith("invalid")
                reason = "blocked" if plan.reason == "blocked_approach" else "unreachable"
                outcome[world] = OUTCOMES.index("invalid_target" if invalid else reason)
                continue
            # Where to put it is decided from the picture: red goes to the tray.
            if by_row:
                red, height = bool(selected_red[world]), selected_surface[world]
            else:
                red, height = self._seen_at(world, plan.position)
            if not red and int(controller.placed[world]) >= MAX_GREEN:
                outcome[world] = OUTCOMES.index("no_free_place")
                continue
            plans[world] = plan
            to_tray[world] = red
            surface[world] = float(plan.position[2]) + 0.015 if height is None else height
        planned = torch.zeros(n, dtype=torch.bool)
        planned[list(plans)] = True

        before_time = controller.time.clone()
        seen_before = self.revealed.clone()
        self.held[:] = -1
        self.touches[:] = 0
        controller.grasped[:] = False
        self.frozen &= ~planned
        controller.start(plans, to_tray, surface)
        self._run()
        outcome = torch.where(planned, controller.outcome, outcome)

        controller_outcome = outcome.clone()
        # The referee: what really happened to the cubes.
        delivered = torch.zeros(n, dtype=torch.bool)
        picked_red, red_lost = torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
        for world in active.nonzero().flatten().tolist():
            red, held = int(self.red[world]), int(self.held[world])
            picked_red[world] = held == red
            delivered[world] = self._in_tray(world, red)
            name = OUTCOMES[int(outcome[world])]
            if delivered[world]:
                name = "delivered"
            elif name == "delivered" or (name == "removed" and not (
                    held >= 0 and held != red and self._off_mound(world, held) and self._on_table(world, held))):
                name = "misplaced"
            outcome[world] = OUTCOMES.index(name)
            red_lost[world] = not bool(delivered[world]) and self._off_mound(world, red)
            point = observed_xy[world]
            observed_result = OUTCOMES[int(controller_outcome[world])] if by_row else name
            if by_row and planned[world]:
                cube = int(self.selected_cube[world])
                if observed_result in ("collision_stop", "empty_grasp", "dropped"):
                    self.failed_grasps[world].add(cube)
                elif observed_result in ("removed", "delivered"):
                    self.failed_grasps[world].discard(cube)
            if observed_result == "removed":
                self.failed_points[world] = [p for p in self.failed_points[world]
                                             if float((p - point).norm()) > CLEARED_DISTANCE]
            elif observed_result != "delivered" and bool(torch.isfinite(point).all()):
                self.failed_points[world].append(point.clone())

        self.picks += active.long()
        step_collisions = torch.where(active, self._pick_collisions(), 0)
        self.collisions += step_collisions
        self.touches[:] = 0
        removed = active & (outcome == OUTCOMES.index("removed"))
        obs = self._observe()
        exhausted = self.picks >= MAX_PICKS
        empty = ~obs["mask"].any(dim=1)
        # With every place taken only the red cube can still be moved, if the camera sees it.
        red_seen = (obs["candidates"][..., CHANNELS.index("is_red")] > 0.5).any(dim=1)
        full = (obs["free_places"] == 0) & (~red_seen | (outcome == OUTCOMES.index("no_free_place")))
        done = active & (delivered | self.fell | exhausted | empty | red_lost | full)
        self.pending |= done
        obs["ready"] = ~self.pending
        info = dict(
            active=active, done=done, delivered=delivered, revealed=self.revealed.clone(),
            newly_revealed=active & self.revealed & ~seen_before, removed=removed, picked_red=picked_red,
            grasped=controller.grasped & active, outcome=outcome, plan_reason=plan_reason,
            fell=active & self.fell, picks=self.picks.clone(), time=controller.time.clone(),
            collisions=self.collisions.clone(),
            step_time=torch.where(active, controller.time - before_time, 0.0),
            step_collisions=step_collisions)
        if by_row:
            # Only measured events and the end-of-episode signal are passed to the student's reward.
            info["observed"] = dict(active=active, done=done.clone(), delivered=self._red_in_tray() & active,
                                    removed=active & (controller_outcome == OUTCOMES.index("removed"))
                                            & controller.grasped,
                                    newly_revealed=info["newly_revealed"], grasped=info["grasped"],
                                    outcome=controller_outcome, step_time=info["step_time"])
        return obs, info

    def close(self):
        self.camera.close()
        self.sim.close()

    def _red_in_tray(self):
        """Detect a red patch inside the tray footprint after the pick has finished."""
        red = self._red_like(self.rgb)
        u = torch.arange(self.camera.width)[None, None, :]
        v = torch.arange(self.camera.height)[None, :, None]
        x = api.CAMERA_POSITION[0] + (u - api.CAMERA_K[0, 2]) * self.depth / self.camera.focal
        y = api.CAMERA_POSITION[1] - (v - api.CAMERA_K[1, 2]) * self.depth / self.camera.focal
        inside = ((x - api.TRAY_CENTRE[0]).abs() < api.TRAY_HALF[0]) & (
            (y - api.TRAY_CENTRE[1]).abs() < api.TRAY_HALF[1])
        return (red & inside).sum(dim=(1, 2)) >= MIN_PIXELS
