"""Execute one planned pick per active world using joint states, finger gap and contact forces.

Each world can independently approach, close, lift, carry, release and retreat.
After placing a green cube the next pick starts above its placement slot.
"""
import torch

import api
from api import CONTROL_PERIOD, JOINT_ACCELERATION_LIMIT, JOINT_SPEED_LIMIT
from .planner import HOME_ROTATION, axis_angle_matrix, build_arm, normalize, resting_joints, rotation_vector


SPEED_TRANSIT, SPEED_DESCEND, SPEED_LIFT = 0.85, 0.25, 0.55                # pinch point, m/s
# The limits on joint speed and acceleration are stated in api.py.  Motor commands stay a
# little under them, because the motors overshoot their command slightly and the joints
# themselves must stay within the limits; motions are planned a further step under.
COMMAND_SHARE = 0.9
PLAN_SHARE = 0.9
LEAD = 0.16                              # seconds the motor command runs ahead of the motion
BACK_OFF_DISTANCE = 0.08                 # retreat along the approach axis after a failed approach
RELEASE_GAP = 0.005                      # a cube is let go about this far above the surface

# Measured on the Robotiq 2F-85 model: for a gap between the pads (m), the motor command that
# gives it and how far the pads' lower edge reaches past the pinch point (m).
GAPS = (0.0001, 0.0098, 0.0172, 0.0246, 0.0320, 0.0392, 0.0464, 0.0533, 0.0601, 0.0668, 0.0731, 0.0793, 0.0851)
COMMANDS = (255.0, 220.0, 200.0, 180.0, 160.0, 140.0, 120.0, 100.0, 80.0, 60.0, 40.0, 20.0, 0.0)
PAD_REACH = (0.0177, 0.0179, 0.0178, 0.0174, 0.0168, 0.0160, 0.0150, 0.0137, 0.0123, 0.0106, 0.0088, 0.0068, 0.0045)


def interpolate_gripper_table(gap, values):
    """Read the gripper table at the given pad gaps."""
    knots = torch.tensor(GAPS, device=gap.device)
    data = torch.tensor(values, device=gap.device)
    segment = torch.searchsorted(knots, gap.clamp(GAPS[0], GAPS[-1])).clamp(1, len(GAPS) - 1)
    low, high = knots[segment - 1], knots[segment]
    share = ((gap - low) / (high - low)).clamp(0, 1)
    return data[segment - 1] + share * (data[segment] - data[segment - 1])


(IDLE, ABOVE, DESCEND, CLOSE, LIFT, CARRY, LOWER, RELEASE, RETREAT, HOME, BACK_OFF) = range(11)
ENTRY = 11


def smooth_step(t):
    """0 to 1 with no jump in speed or acceleration at either end."""
    return t * t * t * (10 + t * (6 * t - 15))


class PickController:
    """Carries out one planned pick per world, all worlds at once."""

    def __init__(self, sim):
        self.sim = sim
        n = sim.num_envs
        self.arm = build_arm(sim.model)
        self.home_joints = resting_joints(self.arm)
        # what the motor command of one joint may do: rad/s, rad/s^2, and rad per control period
        self.top_speed = JOINT_SPEED_LIMIT * COMMAND_SHARE
        self.top_acceleration = JOINT_ACCELERATION_LIMIT * COMMAND_SHARE
        self.joint_step = self.top_speed * CONTROL_PERIOD
        self.tray = torch.tensor(api.TRAY_CENTRE)
        self.slots = api.PLACE_SLOTS
        # cubes are set down with the gripper pointing straight down, fingers along the base y axis
        self.place_rotation = torch.tensor(HOME_ROTATION)
        self.half_turn = torch.diag(torch.tensor([-1.0, -1.0, 1.0]))
        self.open_command = float(interpolate_gripper_table(torch.tensor(api.APPROACH_OPENING), COMMANDS))

        def zeros(*shape, kind=torch.float32):
            return torch.zeros((n, *shape), dtype=kind)

        self.phase = zeros(kind=torch.long)
        self.clock = zeros()                 # seconds spent in the phase
        self.reference = self.home_joints.expand(n, 6).clone()
        self.velocity = zeros(6)             # reference joint velocity, used to lead the motors
        self.command = self.reference.clone()          # joint angles sent to the motors
        self.command_target = self.reference.clone()
        self.command_velocity = zeros(6)
        self.start_joints = zeros(6)
        self.start_position, self.goal_position = zeros(3), zeros(3)
        self.start_matrix, self.turn = zeros(3, 3), zeros(3)
        self.duration = torch.ones(n)
        self.goal_matrix = zeros(3, 3)
        self.grasp_position, self.grasp_matrix = zeros(3), zeros(3, 3)
        self.approach, self.lift_position = zeros(3), zeros(3)
        self.entry_position = zeros(3)
        self.use_entry = zeros(kind=torch.bool)
        self.to_tray = zeros(kind=torch.bool)
        self.surface = zeros()               # seen surface height above the grasp point
        self.held_gap = zeros()              # finger gap while holding: about the cube's side
        self.last_gap = zeros()
        self.still = zeros(kind=torch.long)
        self.guard = zeros(kind=torch.long)
        self.place = zeros(2)                # where the carried cube is to be set down
        self.placed = zeros(kind=torch.long)       # cubes set into places so far: the next free place
        self.outcome = zeros(kind=torch.long)      # index into api.OUTCOMES
        self.grasped = zeros(kind=torch.bool)      # something was between the fingers after the lift
        self.time = zeros()                        # simulated seconds the arm has been moving
        self.empty_grasps = zeros(kind=torch.long)  # cumulative closures on empty space per world

    # ------------------------------------------------------------------ episode bookkeeping
    def reset(self, worlds):
        """Put the arm at rest in the given worlds and forget the previous episode."""
        sim = self.sim
        # The robot's joints come first in the state; reset them and the gripper linkage.
        robot_start = torch.as_tensor(sim.model.qpos0[:sim.cube_qpos_start], dtype=torch.float32).clone()
        robot_start[sim.arm_qpos] = self.home_joints
        sim.qpos[worlds, :sim.cube_qpos_start] = robot_start
        sim.qvel[worlds, :sim.cube_qvel_start] = 0
        sim.ctrl[worlds[:, None], sim.arm_ctrl[None]] = self.home_joints
        sim.ctrl[worlds, sim.finger_ctrl] = 0
        self.rest(worlds)
        self.phase[worlds] = IDLE
        self.placed[worlds] = 0
        self.time[worlds] = 0

    def reset_arm(self, mask):
        """Abandon a pick that takes too long: let go and put the arm back at rest."""
        worlds = mask.nonzero().flatten()
        if not len(worlds):
            return
        sim = self.sim
        sim.qpos[worlds[:, None], sim.arm_qpos[None]] = self.home_joints
        sim.qvel[worlds[:, None], sim.arm_qvel[None]] = 0
        sim.ctrl[worlds[:, None], sim.arm_ctrl[None]] = self.home_joints
        sim.ctrl[worlds, sim.finger_ctrl] = 0
        self.rest(worlds)
        self.phase[worlds] = IDLE
        self.outcome[worlds] = api.OUTCOMES.index("timeout")

    def rest(self, worlds):
        """The motion and the motor commands of these worlds start again from the resting pose."""
        self.reference[worlds] = self.home_joints
        self.command[worlds] = self.home_joints
        self.command_target[worlds] = self.home_joints
        self.command_velocity[worlds] = 0
        self.velocity[worlds] = 0

    # ------------------------------------------------------------------ motion helpers
    def move(self, mask, position, matrix, speed):
        """Start a straight, smooth pinch-point motion for the selected worlds."""
        if not mask.any():
            return
        p, r, _ = self.arm.forward(self.reference)
        turn = rotation_vector(matrix @ r.transpose(1, 2))
        distance = (position - p).norm(dim=-1)
        duration = torch.maximum(1.875 * distance / speed, 1.875 * turn.norm(dim=-1) / 2.4).clamp(min=0.2)
        # Long enough for every joint to stay within its speed and acceleration limits.
        worlds = mask.nonzero().flatten()
        joints = self.arm.solve(self.reference[worlds], position[worlds], matrix[worlds], iterations=25, step=0.2)
        duration[worlds] = torch.maximum(duration[worlds], self.joint_duration(joints - self.reference[worlds]))
        self.start_position = torch.where(mask[:, None], p, self.start_position)
        self.goal_position = torch.where(mask[:, None], position, self.goal_position)
        self.start_matrix = torch.where(mask[:, None, None], r, self.start_matrix)
        self.goal_matrix = torch.where(mask[:, None, None], matrix, self.goal_matrix)
        self.turn = torch.where(mask[:, None], turn, self.turn)
        self.duration = torch.where(mask, duration, self.duration)
        self.clock = torch.where(mask, 0.0, self.clock)

    def follow(self, mask):
        """Advance the reference along its motion; returns the worlds that have arrived."""
        self.velocity.zero_()
        if not mask.any():
            return mask
        t = (self.clock / self.duration).clamp(0, 1)
        s = smooth_step(t[mask])
        start = self.start_position[mask]
        waypoint = start + s[:, None] * (self.goal_position[mask] - start)
        turn = self.turn[mask]
        matrix = axis_angle_matrix(normalize(turn), s * turn.norm(dim=-1)) @ self.start_matrix[mask]
        target = self.reference.clone()
        target[mask] = self.arm.solve(self.reference[mask], waypoint, matrix, iterations=2)
        new = self.limit_speed(mask, target)
        self.velocity[mask] = (new[mask] - self.reference[mask]) / CONTROL_PERIOD
        self.reference[mask] = new[mask]
        actual = self.sim.tcp
        error = (actual - self.goal_position).norm(dim=-1)
        arrived = (t >= 1) & ((error < 0.004) | (self.clock > self.duration + 1.5))
        return mask & arrived

    def joint_duration(self, change):
        """Seconds a smooth motion needs so that no joint (M, 6) exceeds its limits."""
        change = change.abs()
        by_speed = 1.875 * change / (self.top_speed * PLAN_SHARE)
        by_acceleration = torch.sqrt(5.774 * change / (self.top_acceleration * PLAN_SHARE))
        return torch.maximum(by_speed, by_acceleration).amax(dim=-1)

    def motor_command(self, target):
        """Follow the target joint angles without ever exceeding speed or acceleration."""
        dt = CONTROL_PERIOD
        lag = self.command_target - self.command
        catch_up = torch.sign(lag) * torch.minimum(torch.sqrt(2 * self.top_acceleration * lag.abs()), lag.abs() / dt)
        wanted = ((target - self.command_target) / dt + catch_up).clamp(-self.top_speed, self.top_speed)
        limit = self.top_acceleration * dt
        self.command_velocity = self.command_velocity + (wanted - self.command_velocity).clamp(-limit, limit)
        self.command = self.command + self.command_velocity * dt
        self.command_target = target
        return self.command

    def limit_speed(self, mask, new):
        """Slow a whole motion down wherever one joint would have to turn too fast."""
        change = new - self.reference
        excess = (change.abs() / self.joint_step).amax(dim=1).clamp(min=1.0)
        self.clock = torch.where(mask, self.clock - CONTROL_PERIOD * (1 - 1 / excess), self.clock)
        return self.reference + change / excess[:, None]

    # ------------------------------------------------------------------ starting a pick
    def start(self, plans, to_tray, surface):
        """Begin the planned picks.

        plans    {world: Plan} with plan.ok
        to_tray  (N,) the cube goes to the tray (it looked red), otherwise to the next free place
        surface  (N,) height of the surface the camera saw above each grasp point
        """
        if not plans:
            return
        mask = torch.zeros_like(self.to_tray)
        pregrasp = torch.zeros_like(self.grasp_position)
        opening = torch.full_like(self.held_gap, api.APPROACH_OPENING)
        for world, plan in plans.items():
            mask[world] = True
            self.grasp_position[world] = plan.position
            self.grasp_matrix[world] = plan.rotation
            self.approach[world] = plan.approach
            self.lift_position[world] = plan.lift
            pregrasp[world] = plan.pregrasp
            self.use_entry[world] = plan.transit is not None
            if plan.transit is not None:
                self.entry_position[world] = plan.pregrasp
                pregrasp[world] = plan.transit
            opening[world] = plan.opening
        self.to_tray = torch.where(mask, to_tray, self.to_tray)
        self.surface = torch.where(mask, surface, self.surface)
        self.outcome[mask] = 0
        self.grasped[mask] = False
        self.guard[mask] = 0
        self.sim.ctrl[:, self.sim.finger_ctrl] = torch.where(
            mask, interpolate_gripper_table(opening, COMMANDS), self.sim.ctrl[:, self.sim.finger_ctrl])
        self.reference[mask] = self.sim.qpos[mask][:, self.sim.arm_qpos]
        self.switch(mask, ABOVE)
        self.move(mask, pregrasp, self.grasp_matrix, SPEED_TRANSIT)

    # ------------------------------------------------------------------ one control period
    def update(self):
        """Set the motor targets for the next control period and switch phases."""
        sim = self.sim
        self.clock += CONTROL_PERIOD
        moving = torch.isin(self.phase, torch.tensor([ABOVE, ENTRY, DESCEND, LIFT, CARRY, LOWER, RETREAT, BACK_OFF]))
        arrived = self.follow(moving) | self.follow_home(self.phase == HOME)
        phase = self.phase.clone()
        gap = self.pad_gap()
        empty = gap < api.EMPTY_OPENING
        finger = sim.finger_ctrl

        # A long slanted line may take a reachable grasp beyond the workspace at transit height.
        # In that case first descend to a point above the pile, then follow the local slanted line.
        enter = arrived & (phase == ABOVE) & self.use_entry
        self.switch(enter, ENTRY)
        self.move(enter, self.entry_position, self.grasp_matrix, SPEED_DESCEND)
        step = arrived & (((phase == ABOVE) & ~self.use_entry) | (phase == ENTRY))
        self.switch(step, DESCEND)
        self.move(step, self.grasp_position, self.grasp_matrix, SPEED_DESCEND)

        # DESCEND -> CLOSE, or give up if the pinch point could not get there
        done = arrived & (phase == DESCEND)
        close = done & ((sim.tcp - self.grasp_position).norm(dim=-1) < 0.006)
        self.switch(close, CLOSE)
        sim.ctrl[:, finger] = torch.where(close, COMMANDS[0], sim.ctrl[:, finger])
        self.still[close] = 0
        self.stop(done & ~close, "collision_stop")

        # CLOSE -> LIFT once the fingers have stopped moving
        closing = phase == CLOSE
        self.still = torch.where(closing & ((gap - self.last_gap).abs() < 0.0002), self.still + 1, 0)
        self.last_gap = gap
        settled = closing & (((self.clock > 0.3) & (self.still >= 5)) | (self.clock > 1.5))
        empty_grasp = settled & empty
        self.empty_grasps += empty_grasp
        self.stop(empty_grasp, "empty_grasp")
        lift = settled & ~empty
        self.held_gap = torch.where(lift, gap, self.held_gap)
        self.switch(lift, LIFT)
        self.move(lift, self.lift_position, self.grasp_matrix, SPEED_LIFT)

        # LIFT -> CARRY if the fingers still hold something
        done = arrived & (phase == LIFT)
        self.stop(done & empty, "dropped")
        carry = done & ~empty
        if carry.any():
            self.grasped |= carry
            place = self.slots[self.placed.clamp(max=len(self.slots) - 1)]
            place = torch.where(self.to_tray[:, None], self.tray.expand_as(place), place)
            self.place = torch.where(carry[:, None], place, self.place)
            # pointing straight down, whichever of the two ways round needs less turning
            level = self.place_rotation.expand(sim.num_envs, 3, 3)
            flip = (sim.tcp_matrix[:, :, 1] * level[:, :, 1]).sum(dim=-1) < 0
            level = torch.where(flip[:, None, None], self.half_turn @ level, level)
            goal = torch.cat([self.place, torch.full_like(self.place[:, :1], api.SAFE_HEIGHT)], dim=1)
            self.switch(carry, CARRY)
            self.move(carry, goal, level, SPEED_TRANSIT)

        # CARRY -> LOWER: come straight down until the cube is just above the surface
        done = arrived & (phase == CARRY)
        self.stop(done & empty, "dropped")
        lower = done & ~empty
        if lower.any():
            floor = torch.where(self.to_tray, api.TRAY_FLOOR, 0.0)
            # The cube's side is about the finger gap; it was gripped this far below its top.
            below = (self.held_gap - (self.surface - self.grasp_position[:, 2])).clamp(0.0, 0.07)
            fingers = interpolate_gripper_table(self.held_gap, PAD_REACH) + 0.002      # the pads reach this far below the TCP
            height = floor + torch.maximum(below, fingers) + RELEASE_GAP
            self.switch(lower, LOWER)
            self.move(lower, torch.cat([self.place, height[:, None]], dim=1), self.goal_matrix.clone(),
                      SPEED_DESCEND)

        # LOWER -> RELEASE
        self.release(arrived & (phase == LOWER))

        # RELEASE or BACK_OFF -> RETREAT straight up, clear of everything
        done = ((phase == RELEASE) & (self.clock > 0.3)) | (arrived & (phase == BACK_OFF))
        self.retreat(done)

        # After a green placement the next camera decision is taken above its slot.
        retreated = arrived & (phase == RETREAT)
        parked = retreated & (self.outcome == api.OUTCOMES.index("removed")) & (
            (sim.tcp - self.goal_position).norm(dim=-1) < 0.004)
        self.switch(parked, IDLE)
        self.go_home(retreated & ~parked)
        self.switch(arrived & (phase == HOME), IDLE)

        lead = LEAD * self.velocity
        targets = torch.clamp(self.reference + lead.clamp(-0.28, 0.28),
                              self.arm.limits[:, 0], self.arm.limits[:, 1])
        sim.ctrl[:, sim.arm_ctrl] = self.motor_command(targets)
        self.time += torch.where(self.phase != IDLE, CONTROL_PERIOD, 0.0)

    def switch(self, mask, phase):
        self.phase = torch.where(mask, phase, self.phase)
        self.clock = torch.where(mask, 0.0, self.clock)

    def go_home(self, mask):
        """Return to the reset pose after a tray delivery or a recovery."""
        if mask.any():
            self.switch(mask, HOME)
            self.start_joints = torch.where(mask[:, None], self.reference, self.start_joints)
            duration = self.joint_duration(self.home_joints - self.reference).clamp(min=0.2)
            self.duration = torch.where(mask, duration, self.duration)

    def follow_home(self, mask):
        """Advance the joint-space return; returns the worlds that have arrived."""
        t = (self.clock / self.duration).clamp(0, 1)
        s = smooth_step(t)
        new = self.limit_speed(mask, self.start_joints + s[:, None] * (self.home_joints - self.start_joints))
        self.velocity = torch.where(mask[:, None], (new - self.reference) / CONTROL_PERIOD, self.velocity)
        self.reference = torch.where(mask[:, None], new, self.reference)
        error = (self.sim.qpos[:, self.sim.arm_qpos] - self.home_joints).abs().amax(dim=-1)
        return mask & (t >= 1) & ((error < 0.03) | (self.clock > self.duration + 1.5))

    def release(self, mask):
        """Open just wide enough to let go, and note where the cube was meant to go."""
        if not mask.any():
            return
        opening = (self.held_gap + 0.012).clamp(max=api.GRIPPER_MAX_OPENING)
        finger = self.sim.finger_ctrl
        self.sim.ctrl[:, finger] = torch.where(mask, interpolate_gripper_table(opening, COMMANDS), self.sim.ctrl[:, finger])
        result = torch.where(self.to_tray, api.OUTCOMES.index("delivered"), api.OUTCOMES.index("removed"))
        self.outcome = torch.where(mask, result, self.outcome)
        self.placed += (mask & ~self.to_tray).long()
        self.switch(mask, RELEASE)

    def retreat(self, mask):
        if mask.any():
            goal = self.sim.tcp.clone()
            goal[:, 2] = torch.clamp(goal[:, 2] + 0.06, min=api.SAFE_HEIGHT)
            self.switch(mask, RETREAT)
            self.move(mask, goal, self.goal_matrix.clone(), SPEED_LIFT)

    def stop(self, mask, reason):
        """End a pick that went wrong: open the fingers and get away from the pile."""
        if not mask.any():
            return
        self.outcome = torch.where(mask, api.OUTCOMES.index(reason), self.outcome)
        finger = self.sim.finger_ctrl
        self.sim.ctrl[:, finger] = torch.where(mask, self.open_command, self.sim.ctrl[:, finger])
        approaching = mask & ((self.phase == ABOVE) | (self.phase == DESCEND) | (self.phase == CLOSE))
        self.retreat(mask & ~approaching)
        if approaching.any():                       # first back out the way the fingers came
            goal = self.sim.tcp - self.approach * BACK_OFF_DISTANCE
            self.switch(approaching, BACK_OFF)
            self.move(approaching, goal, self.goal_matrix.clone(), SPEED_LIFT)

    # ------------------------------------------------------------------ feeling contacts
    def after_physics(self, contacts):
        """Stop the arm when it runs into something.

        contacts: (world, geoms, normal force) of the simulator.  Only the robot's own side of
        each contact is used, as force sensors would measure it.
        """
        sim = self.sim
        n = sim.num_envs
        world, geoms, force = contacts
        first, second = geoms[:, 0], geoms[:, 1]
        robot_first = sim.geom_is_robot[first]
        outside = (robot_first ^ sim.geom_is_robot[second]) & (force > 0)
        w, f = world[outside], force[outside]
        pad = sim.geom_pad[torch.where(robot_first, first, second)[outside]] >= 0

        def strongest(chosen):
            result = torch.zeros(n)
            result.scatter_reduce_(0, w[chosen], f[chosen], "amax")
            return result

        anywhere, body = strongest(torch.ones_like(pad)), strongest(~pad)
        approaching = (self.phase == ABOVE) | (self.phase == ENTRY) | (self.phase == DESCEND)
        self.guard = torch.where(approaching & (anywhere > api.FORCE_LIMIT), self.guard + 1, 0)
        self.stop(approaching & ((self.guard >= 2) | (anywhere > api.FORCE_LIMIT_PEAK)), "collision_stop")
        # While setting a cube down the pads hold it; a knock elsewhere ends the lowering early.
        self.release((self.phase == LOWER) & (body > api.FORCE_LIMIT_PEAK))

    def pad_gap(self):
        """Distance between the two finger pads of each gripper (m)."""
        sim = self.sim
        centres = sim.pad_centres                                     # (N, 4, 3): two left, then two right
        across = centres[:, :2].mean(dim=1) - centres[:, 2:].mean(dim=1)
        distance = across.norm(dim=-1)
        normal = across / distance[:, None].clamp(min=1e-6)
        axes = sim.pad_matrices.transpose(-1, -2) @ normal[:, None, :, None]
        half = (axes.squeeze(-1).abs() * sim.pad_size).sum(dim=-1)    # each box's half thickness
        return (distance - half.view(-1, 2, 2).amax(dim=-1).sum(dim=-1)).clamp(min=0.0)
