"""Turn SolidCraft's export (model/arm.xml) into a simulation model (model/arm_sim.xml).

Adds realistic weights, servo strength and speed, simple contact shapes, a floor and a cube.
Run again after every new export. Change the numbers below once you have measured real parts.
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

MODEL = Path(__file__).parent / "model"

# ---- Numbers to replace with your own measurements ------------------------------------
PRINT = 0.87        # g/cm3, average of a printed part (PLA, walls plus partial infill)
STEEL, ALU, CABLE = 7.85, 2.70, 3.0
MG996R_G, MG90S_G = 55.0, 13.4
# Servo datasheet values at 6 V: stall torque (N m), no-load speed (rad/s)
MG996R = (1.08, 7.5)
MG90S = (0.216, 10.5)
# joint: (servo, gear ratio, friction N m, motor rotor inertia at the joint kg m2). The last
# two are guesses, not datasheet values.
SERVOS = {
    "J1_Base_Yaw": (MG90S, 1.0, 0.010, 0.0010),
    "J2_Shoulder": (MG996R, 1.5, 0.030, 0.0050),
    "J3_Elbow": (MG90S, 2.0, 0.015, 0.0020),
    "J4_Wrist": (MG90S, 1.0, 0.008, 0.0005),
    "J5_Gripper": (MG90S, 1.0, 0.008, 0.0005),
}
FULL_TORQUE_ERROR = np.radians(3)   # position error at which a servo pushes with full force
# ---------------------------------------------------------------------------------------

# CAD figures: part -> (volume mm3, centre of mass in mm, density or fixed weight), measured
# with the arm posed at CAD_POSE.
CAD_POSE = {"J2_Shoulder": -35, "Shoulder_Pinion_Turn": -52.5, "J3_Elbow": 80,
            "Elbow_Pinion_Turn": -160, "J4_Wrist": -40, "J5_Gripper": -25, "Right_Finger_Pivot": 25}
g = lambda grams: ("g", grams)
PARTS = {
    "Turret_Assembly": [
        (164536.6, (0.768, -0.243, 71.661), PRINT), (2104.5, (0, 0, 36.081), PRINT),
        (2309.1, (0, -33.5, 124), g(12)), (2309.1, (0, 33.5, 124), g(12)),
        (30660.4, (9.831, -8.470, 86.5), g(MG996R_G)), (164.2, (-30.275, -22.25, 86.5), CABLE),
        (187.3, (0, 0, 35.074), PRINT)],
    "Shoulder_Pinion_Assembly": [
        (1331.2, (0, 16.1, 86.5), ALU), (4572.7, (0, 22.471, 86.5), PRINT)],
    "Upper_Arm_Assembly": [
        (70189.1, (22.869, -2.657, 156.660), PRINT), (7046.1, (52.125, -3.600, 198.443), g(MG90S_G)),
        (75.1, (55.544, -13.25, 213.350), CABLE), (907.1, (68.829, -20, 222.298), g(5)),
        (907.1, (68.829, 12.9, 222.298), g(5)), (5351.4, (0, 0, 124), STEEL)],
    "Elbow_Pinion_Assembly": [
        (187.3, (55.063, 12.774, 202.639), PRINT), (1945.1, (55.063, 16.190, 202.639), PRINT)],
    "Forearm_Assembly": [
        (36053.3, (109.522, -5.637, 203.323), PRINT), (7046.1, (154.818, 0.400, 182.201), g(MG90S_G)),
        (75.1, (170.092, -9.25, 181.423), CABLE), (809.9, (68.829, -3.55, 222.298), PRINT),
        (1444.2, (68.829, -4.888, 222.298), STEEL), (907.1, (159.460, -25.7, 180.036), g(5)),
        (907.1, (159.460, -18, 180.036), g(5))],
    "Gripper_Assembly": [
        (187.3, (159.460, 16.774, 180.036), PRINT), (78.4, (159.460, -21.85, 180.036), STEEL),
        (813.4, (159.460, -26.133, 180.036), STEEL), (18924.1, (169.296, -4.284, 157.012), PRINT),
        (7046.1, (186.766, -11.100, 149.873), g(MG90S_G)), (75.1, (197.967, -20.75, 139.458), CABLE),
        (285.9, (167.179, 8.7, 135.087), g(1.5))],
    "Left_Finger": [
        (187.3, (188.931, 5.274, 145.230), PRINT), (7737.0, (211.032, 7.744, 128.895), PRINT)],
    "Right_Finger": [(7633.3, (165.477, 7.678, 107.270), PRINT)],
}
EXPORT_DENSITY = 1.29  # g/cm3 that SolidCraft gave every part


def grams(volume, kind):
    return kind[1] if isinstance(kind, tuple) else volume / 1000 * kind


def link_masses(m, cad):
    """Real weight and centre of mass of every link, in the link's own frame (kg, m)."""
    d = mujoco.MjData(m)
    for j, deg in cad["pose"].items():
        d.joint(j).qpos = np.radians(deg)
    mujoco.mj_kinematics(m, d)
    out = {}
    for name, parts in cad["parts"].items():
        b = m.body(name).id
        world = np.array([p[1] for p in parts]) / 1000
        local = (world - d.xpos[b]) @ d.xmat[b].reshape(3, 3)
        # The same table at the export's density must give the export's own figures.
        w = np.array([p[0] for p in parts]) * EXPORT_DENSITY / 1e6
        assert abs(w.sum() - m.body_mass[b]) < 0.002 * m.body_mass[b] + 1e-6, f"{name}: mass differs"
        gap = np.linalg.norm(w @ local / w.sum() - m.body_ipos[b])
        assert gap < 1e-4, f"{name}: centre of mass is {gap * 1000:.2f} mm off, re-measure PARTS"
        w = np.array([grams(p[0], p[2]) for p in parts]) / 1000
        out[name] = (w.sum(), w @ local / w.sum(), w.sum() / m.body_mass[b])
    return out


def slab_points(m, body, axis, cuts):
    """Corner points of a link's mesh cut into slabs; each slab becomes one convex shape."""
    geom = m.body(body).geomadr[0]
    k = m.geom_dataid[geom]
    v = m.mesh_vert[m.mesh_vertadr[k]:][:m.mesh_vertnum[k]]
    f = m.mesh_face[m.mesh_faceadr[k]:][:m.mesh_facenum[k]]
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, m.geom_quat[geom])
    v = v @ rot.reshape(3, 3).T + m.geom_pos[geom]
    a, b = np.vstack([v[f[:, [0, 1]]], v[f[:, [1, 2]]], v[f[:, [2, 0]]]]).transpose(1, 0, 2)
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        pts = [v[(v[:, axis] >= lo) & (v[:, axis] <= hi)]]
        for plane in (lo, hi):
            cross = (a[:, axis] - plane) * (b[:, axis] - plane) < 0
            t = (plane - a[cross, axis]) / (b[cross, axis] - a[cross, axis])
            pts.append(a[cross] + t[:, None] * (b[cross] - a[cross]))
        yield np.unique(np.vstack(pts).round(5), axis=0)


# link: (axis, slab limits in m). Finger slabs leave out the gear hub, so the gears never
# "collide"; their coupling is an exact link instead.
FINGER = [-0.0661, -0.042, -0.036, -0.030, -0.022, -0.0135]
SHAPES = {
    "Turret_Assembly": (2, [0.0005, 0.010, 0.045, 0.082]),
    "Upper_Arm_Assembly": (1, [-0.0239, 0.03, 0.133]),
    "Forearm_Assembly": (1, [-0.112, 0.017]),
    "Gripper_Assembly": (1, [-0.0091, 0.0601]),
    "Left_Finger": (1, FINGER),
    "Right_Finger": (1, FINGER),
}


def fmt(values):
    return " ".join(f"{x:.6g}" for x in np.ravel(values))


SWINGING = dict(folder=MODEL, pose=CAD_POSE, parts=PARTS, shapes=SHAPES, tip=FINGER[:2], ignore=[])


def main(cad=SWINGING):
    MODEL, PARTS, SHAPES = cad["folder"], cad["parts"], cad["shapes"]
    m = mujoco.MjModel.from_xml_path(str(MODEL / "arm.xml"))
    tree = ET.parse(MODEL / "arm.xml")
    root = tree.getroot()
    asset, world = root.find("asset"), root.find("worldbody")
    bodies = {b.get("name"): b for b in world.iter("body")}

    root.insert(1, ET.Element("option", timestep="0.002", integrator="implicitfast",
                              cone="elliptic", impratio="10"))
    vis = ET.Element("visual")
    ET.SubElement(vis, "global", offwidth="1280", offheight="960")
    ET.SubElement(vis, "headlight", ambient="0.4 0.4 0.4", diffuse="0.5 0.5 0.5")
    root.insert(2, vis)

    # Detailed meshes are for looks only.
    for geom in world.iter("geom"):
        geom.attrib.update(contype="0", conaffinity="0", group="2", mass="0")

    # Weights. Inertia is the exported one scaled to the real weight.
    for name, (mass, com, scale) in link_masses(m, cad).items():
        i = bodies[name].find("inertial")
        old = np.array(i.get("fullinertia").split(), float)
        i.attrib.update(mass=f"{mass:.6g}", pos=fmt(com), fullinertia=fmt(old * scale))

    # Contact shapes.
    solid = dict(group="3", mass="0", rgba="0.2 0.8 0.3 0.4")
    for name, (axis, cuts) in SHAPES.items():
        for n, pts in enumerate(slab_points(m, name, axis, cuts)):
            mesh = f"col_{name}_{n}"
            ET.SubElement(asset, "mesh", name=mesh, vertex=fmt(pts), maxhullvert="64")
            extra = dict(friction="1.0 0.005 0.0001", condim="4") if "Finger" in name else {}
            ET.SubElement(bodies[name], "geom", name=mesh, type="mesh", mesh=mesh, **solid, **extra)
    for n, (r, lo, hi) in enumerate([(0.100, 0, 0.008), (0.075, 0.008, 0.0146), (0.060, 0.0146, 0.0575)]):
        ET.SubElement(bodies["Base_Assembly"], "geom", name=f"col_Base_{n}", type="cylinder",
                      size=fmt([r, (hi - lo) / 2]), pos=fmt([0, 0, (hi + lo) / 2]), **solid)
    contact = ET.SubElement(root, "contact")
    ET.SubElement(contact, "exclude", body1="Base_Assembly", body2="Turret_Assembly")
    for a, b in cad["ignore"]:
        ET.SubElement(contact, "exclude", body1=a, body2=b)

    # Grip point, 12 mm in from the fingertips, midway between the two fingers.
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    grip = m.body("Gripper_Assembly").id
    z = []
    for f in ("Left_Finger", "Right_Finger"):
        p = np.vstack(list(slab_points(m, f, 1, cad["tip"])))
        b = m.body(f).id
        w = p @ d.xmat[b].reshape(3, 3).T + d.xpos[b]
        z.append(((w - d.xpos[grip]) @ d.xmat[grip].reshape(3, 3))[:, 2])
    z = np.concatenate(z)
    ET.SubElement(bodies["Gripper_Assembly"], "site", name="grip", size="0.003",
                  pos=fmt([0, 0.098, (z.min() + z.max()) / 2]), rgba="1 0 0 1")

    # Servos: hold a target angle, limited by stall torque, and slow down as they near top speed.
    act = root.find("actuator")
    act.clear()
    joints = {j.get("name"): j for j in world.iter("joint")}
    for name, ((stall, speed), ratio, friction, rotor) in SERVOS.items():
        torque, top = stall * ratio, speed / ratio
        joints[name].attrib.update(damping=f"{torque / top:.4g}", frictionloss=f"{friction}",
                                   armature=f"{rotor}")
        ET.SubElement(act, "position", name=name, joint=name, kp=f"{torque / FULL_TORQUE_ERROR:.4g}",
                      ctrlrange=joints[name].get("range"), forcerange=fmt([-torque, torque]))

    # Gears and linkages are rigid parts. MuJoCo's default link is soft enough to give more than
    # 10 degrees under grip load, so make it stiff, and give the light parts a little inertia.
    for link in root.find("equality"):
        link.attrib.update(solref="0.004 1", solimp="0.99 0.999 0.001")
        joints[link.get("joint1")].set("armature", "0.00002")

    # Floor, light and a 20 mm printed cube.
    ET.SubElement(world, "geom", name="floor", type="plane", size="1 1 0.1", rgba="0.75 0.77 0.8 1")
    ET.SubElement(world, "light", pos="0.3 -0.5 1.2", dir="-0.2 0.4 -1", diffuse="0.6 0.6 0.6")
    cube = ET.SubElement(world, "body", name="cube", pos="0.18 0 0.01")
    ET.SubElement(cube, "freejoint", name="cube")
    ET.SubElement(cube, "geom", name="cube", type="box", size="0.01 0.01 0.01", mass="0.010",
                  rgba="0.1 0.55 0.9 1", friction="1.0 0.005 0.0001", condim="4")

    ET.indent(tree)
    tree.write(MODEL / "arm_sim.xml", encoding="utf-8")
    m = mujoco.MjModel.from_xml_path(str(MODEL / "arm_sim.xml"))
    moving = sum(m.body(b).mass[0] for b in PARTS if b not in ("Turret_Assembly", "Shoulder_Pinion_Assembly"))
    print(f"arm_sim.xml written: {m.njnt - 1} arm joints, {m.nu} servos, moving arm {moving * 1000:.0f} g")


if __name__ == "__main__":
    main()
