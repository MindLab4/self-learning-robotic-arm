"""Checks for model/arm_sim.xml: self-contact, holding load, movement, and picking up a cube."""
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
m = mujoco.MjModel.from_xml_path(str(HERE / "model" / "arm_sim.xml"))
SERVOS = [m.actuator(i).name for i in range(m.nu)]
LINKED = {"Shoulder_Pinion_Turn": ("J2_Shoulder", 1.5), "Elbow_Pinion_Turn": ("J3_Elbow", -2.0),
          "Right_Finger_Pivot": ("J5_Gripper", -1.0)}
results = []


def check(name, ok, detail):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")


def pose(d, q):
    """Put the arm at the servo angles q (rad), gears included, at rest, holding there."""
    mujoco.mj_resetData(m, d)
    for n, v in zip(SERVOS, q):
        d.joint(n).qpos = v
    for n, (src, k) in LINKED.items():
        d.joint(n).qpos = k * d.joint(src).qpos[0]
    d.ctrl[:] = q
    mujoco.mj_forward(m, d)


def angles(d):
    return np.array([d.joint(n).qpos[0] for n in SERVOS])


def self_contacts(d):
    out = set()
    for c in d.contact:
        a, b = (m.body(m.geom_bodyid[g]).name for g in (c.geom1, c.geom2))
        if c.dist < 0 and "world" not in (a, b) and "cube" not in (a, b):
            out.add(tuple(sorted((a, b))))
    return out


def ik(target, start):
    """Servo angles (first four) that put the grip point at target with the gripper pointing down."""
    d, q = mujoco.MjData(m), np.array(start, float)
    dof = [m.joint(n).dofadr[0] for n in SERVOS[:4]]
    lo, hi = m.actuator_ctrlrange[:4].T
    grip = m.body("Gripper_Assembly").id
    for _ in range(300):
        pose(d, q)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, m.site("grip").id)
        point = d.xmat[grip].reshape(3, 3)[:, 1]
        err = np.r_[target - d.site("grip").xpos, 0.1 * np.cross(point, [0, 0, -1])]
        if np.linalg.norm(err) < 1e-5:
            break
        J = np.vstack([jp, 0.1 * jr])[:, dof]
        q[:4] = np.clip(q[:4] + 0.5 * np.linalg.solve(J.T @ J + 1e-7 * np.eye(4), J.T @ err), lo, hi)
    return q[:4], np.linalg.norm(target - d.site("grip").xpos), np.degrees(np.arccos(np.clip(-point[2], -1, 1)))


d = mujoco.MjData(m)

# 1. Each joint through its whole travel, one at a time, from upright.
hits = set()
for i, n in enumerate(SERVOS):
    for v in np.linspace(*m.actuator_ctrlrange[i], 37):
        q = np.zeros(m.nu)
        q[i] = v
        pose(d, q)
        hits |= {(n, *h) for h in self_contacts(d)}
check("No self-contact, joints one at a time", not hits, sorted(hits) or "clear")

# 2. Arm straight out: does it hold, and how hard do the servos work?
flat = np.radians([0, -90, 0, 0, 0])
for load in (0.0, 0.05, 0.10):
    pose(d, flat)
    for _ in range(int(2 / m.opt.timestep)):
        jp = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, None, m.site("grip").id)
        d.qfrc_applied[:] = jp.T @ [0, 0, -9.81 * load]
        mujoco.mj_step(m, d)
    pose_sag = np.degrees(np.abs(angles(d) - flat)).max()
    bias = d.qfrc_bias - d.qfrc_applied
    share = {n: abs(bias[m.joint(n).dofadr[0]]) / m.actuator(n).forcerange[1] for n in SERVOS[1:4]}
    check(f"Holds straight out with {load * 1000:.0f} g", pose_sag < 5 and max(share.values()) < 1,
          f"sag {pose_sag:.1f} deg, motor load " + ", ".join(f"{k[3:]} {v:.0%}" for k, v in share.items()))

# 3. Move to a target and settle.
goal = np.radians([60, -35, 80, -40, -25])
pose(d, np.zeros(m.nu))
d.ctrl[:] = goal
reach = None
while d.time < 3:
    mujoco.mj_step(m, d)
    if reach is None and np.degrees(np.abs(angles(d) - goal)).max() < 3:
        reach = d.time
err = np.degrees(np.abs(angles(d) - goal)).max()
gear = max(abs(np.degrees(d.joint(n).qpos[0] - k * d.joint(s).qpos[0])) for n, (s, k) in LINKED.items())
check("Moves to a target", err < 3 and reach is not None, f"within 3 deg after {reach or float('nan'):.2f} s, final error {err:.1f} deg")
check("Gears stay linked", gear < 1, f"largest slip {gear:.2f} deg")

# 4. Pick up the cube, lift it, hold it for a second.
OPEN, SHUT = np.radians(-28), 0.0
cube = np.array([0.18, 0.0, 0.010])
start = np.radians([0, -40, 80, -60, 0])
above, e1, t1 = ik(cube + [0, 0, 0.06], start)
down, e2, t2 = ik(cube + [0, 0, 0.002], [*above, 0])
check("Can reach the cube from above", max(e1, e2) < 1e-3 and max(t1, t2) < 1,
      f"off by {max(e1, e2) * 1000:.2f} mm, tilt {max(t1, t2):.1f} deg, angles {np.degrees(down).round(0)}")
pose(d, [*above, OPEN])
frames, renderer = [], mujoco.Renderer(m, 960, 1280)
cam, opt = mujoco.MjvCamera(), mujoco.MjvOption()
cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.07, 0, 0.11], 0.62, 125, -18
opt.geomgroup[3] = 0
steps = [("open", above, OPEN, 0.5), ("down", down, OPEN, 1.0), ("grip", down, SHUT, 0.7),
         ("lift", above, SHUT, 1.0), ("hold", above, SHUT, 1.0)]
prev, wall = np.array([*above, OPEN]), 0.0
for name, arm, grip, secs in steps:
    new, n = np.array([*arm, grip]), int(secs / m.opt.timestep)
    t0 = time.perf_counter()
    for i in range(n):
        d.ctrl[:] = prev + (new - prev) * min(1, i / (0.7 * n))
        mujoco.mj_step(m, d)
    wall += time.perf_counter() - t0
    prev = new
    renderer.update_scene(d, cam, opt)
    frames.append(Image.fromarray(renderer.render()))
    print(f"      {name}: cube {(d.body('cube').xpos * 1000).round(1)} mm, grip {(d.site('grip').xpos * 1000).round(1)} mm")
height = d.body("cube").xpos[2]
check("Picks up and holds the 10 g cube", height > 0.05, f"cube at {height * 1000:.0f} mm")
print(f"      speed: {sum(s[3] for s in steps) / wall:.0f}x real time on one CPU core")

sheet = Image.new("RGB", (1280, 960))
for i, k in enumerate((0, 1, 2, 4)):
    sheet.paste(frames[k].resize((640, 480)), (640 * (i % 2), 480 * (i // 2)))
sheet.save(HERE / "pick_test.png")
print(f"\n{sum(results)} of {len(results)} checks passed")
raise SystemExit(not all(results))
