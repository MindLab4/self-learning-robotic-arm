"""Reach task: move the grip point to a target and stay there.

Sees (14 numbers): the 4 angles it has commanded, the target, the way from the commanded grip
point to the target, and its last action. Nothing here needs a joint sensor, because MG996R and
MG90S servos cannot report their angle. The reward does use the true simulated position.
Does (4 numbers, -1..1): turn the base, shoulder, elbow and wrist targets by up to MAX_TURN.
"""
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

MODEL = Path(__file__).parent / "model" / "arm_sim.xml"
JOINTS = ["J1_Base_Yaw", "J2_Shoulder", "J3_Elbow", "J4_Wrist"]
GEARS = {"Shoulder_Pinion_Turn": (1, 1.5), "Elbow_Pinion_Turn": (2, -2.0)}
MAX_TURN = 0.10       # rad per decision, 2 rad/s at 20 decisions a second
SUBSTEPS = 25         # 25 x 2 ms = 50 ms per decision
EPISODE = 60          # decisions, 3 s
CLOSE = 0.010         # m, counts as reached
MIN_HEIGHT = 0.02     # m, lowest target above the floor


def load_model():
    spec = mujoco.MjSpec.from_file(str(MODEL))
    spec.delete(spec.body("cube"))
    target = spec.worldbody.add_body(name="target", mocap=True)
    target.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[CLOSE, 0, 0], rgba=[0.1, 0.8, 0.2, 0.6],
                    contype=0, conaffinity=0)
    return spec.compile()


class ReachEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        self.model = load_model()
        self.data = mujoco.MjData(self.model)
        self.ghost = mujoco.MjData(self.model)      # the arm where it was told to be
        self.qadr = np.array([self.model.joint(n).qposadr[0] for n in JOINTS])
        self.low, self.high = self.model.actuator_ctrlrange[:4].T.copy()
        self.site = self.model.site("grip").id
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (14,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (4,), np.float32)

    def _place(self, d, q):
        d.qpos[:] = self.model.qpos0
        d.qpos[self.qadr] = q
        for n, (i, k) in GEARS.items():
            d.joint(n).qpos = k * q[i]

    def _free_pose(self):
        """A random pose touching nothing, with the grip point above the floor."""
        while True:
            q = self.np_random.uniform(self.low, self.high)
            self._place(self.ghost, q)
            mujoco.mj_fwdPosition(self.model, self.ghost)
            if self.ghost.ncon == 0 and self.ghost.site_xpos[self.site][2] > MIN_HEIGHT:
                return q, self.ghost.site_xpos[self.site].copy()

    def _observe(self):
        self._place(self.ghost, self.command)
        mujoco.mj_kinematics(self.model, self.ghost)
        told = self.ghost.site_xpos[self.site]
        return np.concatenate([2 * (self.command - self.low) / (self.high - self.low) - 1,
                               self.target * 4, (self.target - told) * 10,
                               self.last_action]).astype(np.float32)

    def distance(self):
        return float(np.linalg.norm(self.data.site_xpos[self.site] - self.target))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        _, self.target = self._free_pose()
        self.command, _ = self._free_pose()
        mujoco.mj_resetData(self.model, self.data)
        self._place(self.data, self.command)
        self.data.ctrl[:4], self.data.ctrl[4] = self.command, 0.0
        self.data.mocap_pos[0] = self.target
        mujoco.mj_forward(self.model, self.data)
        self.last_action, self.steps = np.zeros(4), 0
        return self._observe(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, float), -1, 1)
        self.command = np.clip(self.command + action * MAX_TURN, self.low, self.high)
        self.data.ctrl[:4] = self.command
        mujoco.mj_step(self.model, self.data, SUBSTEPS)
        mujoco.mj_kinematics(self.model, self.data)
        self.steps += 1
        dist, touching = self.distance(), self.data.ncon > 0
        reward = (-3 * dist + np.exp(-dist / 0.02) - 0.5 * touching
                  - 0.02 * np.square(action).sum() - 0.02 * np.square(action - self.last_action).sum())
        self.last_action = action
        info = {"distance": dist, "touching": touching, "is_success": dist < CLOSE}
        return self._observe(), float(reward), False, self.steps >= EPISODE, info
