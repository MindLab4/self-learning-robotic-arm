"""Pickup task: grip a 20 mm cube on the table, lift it at least 50 mm and keep holding it.

Sees (25 numbers): the 5 angles it has commanded, where the cube is and how it is turned (from a
camera on a real arm), which way the gripper was told to point, and its last two actions.
No joint or touch sensors. The reward does use the true simulated contacts.
Does (5 numbers, -1..1): turn the four arm targets by up to MAX_TURN and the gripper by GRIP_TURN.
"""
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

HERE = Path(__file__).parent
MODELS = {"swinging": HERE / "model" / "arm_sim.xml", "parallel": HERE / "model_parallel" / "arm_sim.xml"}
JOINTS = ["J1_Base_Yaw", "J2_Shoulder", "J3_Elbow", "J4_Wrist", "J5_Gripper"]
MAX_TURN, GRIP_TURN = 0.10, 0.15    # rad per decision
SUBSTEPS = 25                       # 50 ms per decision
EPISODE = 100                       # decisions, 5 s
LIFTED = 0.05                       # m above the table
FLOOR, BRAKE = 0.004, 0.5           # floor guard: lowest fingertip height it may command (m), and
                                    # the share of the height above that it may lose per decision
CLEAR = 0.016                       # m, lowest useful grip point: the fingertips reach 12 mm below it
HOME = np.radians([0, -10, 70, -80, -20])
RADIUS, SIDE = (0.160, 0.205), np.radians(60)   # where cubes appear: distance, angle either side
# Every practice attempt draws new values from these ranges. reset(options={...}) overrides any.
PRACTICE = {
    "delay": (0.0, 0.15),           # s, how late the servos react
    "strength": (0.7, 1.1),         # x datasheet torque
    "stiffness": (0.5, 1.2),        # x how firmly a servo holds its angle
    "friction": (0.35, 1.2),        # fingers on cube
    "size": (0.015, 0.025),         # m, cube edge
    "mass": (0.005, 0.020),         # kg
    "camera": (0.0, 0.004),         # m, sideways error in where the cube seems to be
}
SHOULDER_Z, L1, L2, HAND = 0.124, 0.120, 0.100, 0.098    # m; HAND is wrist to grip point


mujoco.set_mju_user_warning(lambda text: None)     # unstable attempts are counted in step() instead


class PickEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, head_start=0.0, conditions=None, gripper="swinging", gentle=False, guard=False):
        """head_start: share of attempts that begin around the cube, and the same share again with
        the cube already held at some height (training only).
        conditions: ranges or fixed values that replace those in PRACTICE.
        gripper: "swinging" (first design) or "parallel".
        gentle: reward that charges for every tap on the table or itself by its force (training only).
        guard: slow the fingertips down near the table (parallel gripper only). Needs only the
        commanded angles, so a real controller can do the same."""
        self.model = m = mujoco.MjModel.from_xml_path(str(MODELS[gripper]))
        self.gripper, self.gentle, self.guard = gripper, gentle, guard
        self.data, self.ghost = mujoco.MjData(m), mujoco.MjData(m)
        self.head_start, self.conditions = head_start, {**PRACTICE, **(conditions or {})}
        self.qadr = np.array([m.joint(n).qposadr[0] for n in JOINTS])
        # joints that follow a servo through gears or linkages: address, servo, ratio
        order = {m.joint(n).id: i for i, n in enumerate(JOINTS)}
        self.linked = [(m.jnt_qposadr[m.eq_obj1id[e]], order[m.eq_obj2id[e]], m.eq_data[e, 1]) for e in range(m.neq)]
        self.cadr = m.joint("cube").qposadr[0]
        self.low, self.high = m.actuator_ctrlrange.T.copy()
        self.turn = np.array([MAX_TURN] * 4 + [GRIP_TURN])
        self.site, self.hand = m.site("grip").id, m.body("Gripper_Assembly").id
        self.cube, self.cube_geom = m.body("cube").id, m.geom("cube").id
        self.left, self.right = m.body("Left_Finger").id, m.body("Right_Finger").id
        self.servo = m.actuator_gainprm.copy(), m.actuator_biasprm.copy(), m.actuator_forcerange.copy()
        self.finger_geoms = np.isin(m.geom_bodyid, [self.left, self.right])
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (25,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (5,), np.float32)
        self._place(self.ghost, np.zeros(5))    # sideways offset of the grip point from the arm's middle
        mujoco.mj_kinematics(m, self.ghost)
        self.side_offset = self.ghost.site_xpos[self.site][1]

    def _place(self, d, q):
        d.qpos[self.qadr] = q
        for adr, i, k in self.linked:
            d.qpos[adr] = k * q[i]

    def above(self, x, y, z, grip):
        """Servo angles with the gripper pointing straight down and the grip point at x, y, z."""
        r = np.sqrt(max(x * x + y * y - self.side_offset ** 2, 1e-6))
        yaw = np.arctan2(y, x) - np.arctan2(self.side_offset, r)
        h = z + HAND - SHOULDER_Z
        bend = np.arccos(np.clip((r * r + h * h - L1 ** 2 - L2 ** 2) / (2 * L1 * L2), -1, 1))
        lean = np.arctan2(r, h) - np.arctan2(L2 * np.sin(bend), L1 + L2 * np.cos(bend))
        return np.clip([yaw, -lean, bend, lean + bend - np.pi, grip], self.low, self.high)

    def _touching(self):
        """Gripper angle at which the fingers just reach this cube."""
        if self.gripper == "parallel":
            return -np.arcsin((self.half + 0.0008) / 0.032)
        return -(self.half + 0.0015) / 0.054

    @staticmethod
    def tip_height(q):
        """Height of the lower fingertip of the parallel gripper for servo angles q."""
        tilt = q[2] - q[1] - q[3]
        reach, side = 0.110 - 0.032 * (1 - np.cos(q[4])), 0.005 + 0.032 * np.sin(-q[4])
        return (SHOULDER_Z + L1 * np.cos(q[1]) + L2 * np.cos(q[2] - q[1])
                + reach * np.cos(tilt) - side * abs(np.sin(tilt)))

    def _guarded(self, target):
        """The target, or as much of the move towards it as the floor guard allows."""
        now = self.tip_height(self.command)
        limit = min(now, FLOOR + (1 - BRAKE) * (now - FLOOR))
        if self.tip_height(target) >= limit:
            return target
        good, bad = 0.0, 1.0
        for _ in range(7):
            mid = (good + bad) / 2
            if self.tip_height(self.command + mid * (target - self.command)) >= limit:
                good = mid
            else:
                bad = mid
        return self.command + good * (target - self.command)

    def cube_pos(self):
        return self.data.xpos[self.cube]

    def _observe(self):
        self._place(self.ghost, self.command)
        mujoco.mj_kinematics(self.model, self.ghost)
        told, hand = self.ghost.site_xpos[self.site], self.ghost.xmat[self.hand].reshape(3, 3)
        seen, cube = self.cube_pos() + self.camera_error, self.data.xmat[self.cube].reshape(3, 3)
        turned = 4 * (np.arctan2(cube[1, 0], cube[0, 0]) - self.command[0])   # a cube repeats every 90 deg
        return np.concatenate([2 * (self.command - self.low) / (self.high - self.low) - 1,
                               (seen - told) * 10, seen * 4, [np.cos(turned), np.sin(turned)],
                               [hand[2, 1], np.hypot(hand[0, 1], hand[1, 1])],
                               self.last_action, self.earlier_action]).astype(np.float32)

    def _apply(self, conditions):
        """Draw this attempt's servo, cube and camera behaviour and put it in the model."""
        rng, m = self.np_random, self.model
        now = {k: rng.uniform(*v) if isinstance(v, tuple) else v for k, v in conditions.items()}
        self.late = int(round(now["delay"] / m.opt.timestep))       # physics steps
        gain, bias, force = self.servo
        m.actuator_gainprm[:], m.actuator_biasprm[:] = gain, bias
        m.actuator_gainprm[:, 0] *= now["stiffness"]
        m.actuator_biasprm[:, 1] *= now["stiffness"]
        m.actuator_forcerange[:] = force * now["strength"]
        g, self.half = self.cube_geom, now["size"] / 2
        m.geom_size[g], m.geom_rbound[g], m.geom_aabb[g, 3:] = self.half, self.half * 3 ** 0.5, self.half
        m.body_mass[self.cube], m.body_inertia[self.cube] = now["mass"], now["mass"] * now["size"] ** 2 / 6
        m.geom_friction[g, 0] = m.geom_friction[self.finger_geoms, 0] = now["friction"]
        mujoco.mj_setConst(m, self.ghost)       # refresh values that depend on the cube's weight
        way = rng.uniform(0, 2 * np.pi)
        self.camera_error = np.array([np.cos(way), np.sin(way), 0]) * now["camera"]

    def _physics(self, steps):
        """Run physics, noting the hardest push (N) between the arm and the table or itself."""
        m, d, f = self.model, self.data, np.zeros(6)
        while steps > 0:
            n = min(5, steps)               # look every 10 ms: taps are shorter than one decision
            mujoco.mj_step(m, d, n)
            steps -= n
            total = 0.0
            for c in np.flatnonzero(~(m.geom_bodyid[d.contact.geom.reshape(-1, 2)] == self.cube).any(1)):
                mujoco.mj_contactForce(m, d, c, f)
                total += f[0]
            self.push = max(self.push, total)

    def _move(self):
        """50 ms of physics, with the servos following the commands sent self.late steps ago."""
        self.push = 0.0
        whole, part = divmod(self.late, SUBSTEPS)
        self.sent.append(self.command)
        old = lambda n: self.sent[max(0, len(self.sent) - 1 - n)]
        if part:
            self.data.ctrl[:] = old(whole + 1)
            self._physics(part)
        self.data.ctrl[:] = old(whole)
        self._physics(SUBSTEPS - part)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng, m, d = self.np_random, self.model, self.data
        mujoco.mj_resetData(m, d)
        r, side = rng.uniform(*RADIUS), rng.uniform(-SIDE, SIDE)
        x, y = r * np.cos(side), r * np.sin(side)
        spin = side + rng.uniform(-1, 1) * np.radians(20)       # roughly facing the arm
        self._apply({**self.conditions, **(options or {})})
        start, cube_z, fingers = rng.random(), self.half, None
        if start < self.head_start:
            self.command = self.above(x, y, rng.uniform(0.016, 0.06), np.radians(rng.uniform(-40, -18)))
        elif start < 2 * self.head_start:
            cube_z, spin = rng.uniform(0.014, 0.08), side
            self.command, fingers = self.above(x, y, cube_z + 0.002, 0.0), self._touching()
        else:
            self.command = HOME + rng.uniform(-1, 1, 5) * [0.5, 0.1, 0.1, 0.1, 0.1]
        self.command = np.clip(self.command, self.low, self.high)
        pose = self.command.copy()
        if fingers is not None:
            pose[4] = fingers       # just touching the cube, told to shut
        self._place(d, pose)
        d.ctrl[:] = self.command
        d.qpos[self.cadr:self.cadr + 7] = [x, y, cube_z, np.cos(spin / 2), 0, 0, np.sin(spin / 2)]
        mujoco.mj_forward(m, d)
        self.last_action, self.earlier_action, self.steps = np.zeros(5), np.zeros(5), 0
        self.sent, self.spot = [self.command.copy()], self.cube_pos().copy()
        return self._observe(), {}

    def _contacts(self):
        """Is the cube held by both fingers, and is the arm touching itself or the table?"""
        pairs = self.model.geom_bodyid[self.data.contact.geom.reshape(-1, 2)]
        with_cube = pairs[(pairs == self.cube).any(1)]
        held = (with_cube == self.left).any() and (with_cube == self.right).any()
        return bool(held), bool((~(pairs == self.cube).any(1)).any())

    def step(self, action):
        action = np.clip(np.asarray(action, float), -1, 1)
        self.command = np.clip(self.command + action * self.turn, self.low, self.high) if not self.guard else self._guarded(
            np.clip(self.command + action * self.turn, self.low, self.high))
        self._move()
        mujoco.mj_kinematics(self.model, self.data)
        self.steps += 1
        cube = self.cube_pos()
        height = cube[2] - self.half
        aim = cube + [0, 0, max(0.0, CLEAR - self.half)] if self.gentle else cube
        gap = np.linalg.norm(aim - self.data.site_xpos[self.site])
        down = -self.data.xmat[self.hand].reshape(3, 3)[2, 1]
        held, bump = self._contacts()
        success = held and height > LIFTED
        opened = self.command[4] / self.low[4]      # 1 wide open, 0 shut
        reward = 0.5 * (1 - np.tanh(gap / 0.06)) + 0.2 * down
        if gap > 0.03:
            reward -= 0.1 * (opened < 0.5)          # arrive with the gripper open
        elif gap < 0.02:
            reward += 0.2 + 0.8 * (1 - opened)      # around the cube: closing pays
        if held:
            reward += 1.0 + 2.0 * np.clip(height / 0.02, 0, 1) + 2.0 * np.clip(height / 0.06, 0, 1) + 1.0 * success
        else:
            pushed = np.linalg.norm(cube[:2] - self.spot[:2])       # be gentle: knocking it costs
            reward -= 0.5 * np.clip(pushed / 0.02, 0, 1)
        if self.gentle:
            reward -= 3.0 * (self.push > 0.05) + 1.0 * min(self.push, 10.0)
        else:
            reward -= 0.5 * bump
        reward -= 0.02 * np.square(action).sum() + 0.02 * np.square(action - self.last_action).sum()
        self.earlier_action, self.last_action = self.last_action, action
        lost = not 0.11 < np.hypot(cube[0], cube[1]) < 0.27
        broken = sum(w.number for w in self.data.warning) > 0       # physics blew up, attempt is void
        if broken:
            lost, success = True, False
        if lost:
            reward = -5.0
        info = {"held": held, "broken": broken, "height": height, "bump": bump, "push": self.push, "is_success": success}
        return self._observe(), float(reward), bool(lost), self.steps >= EPISODE, info
