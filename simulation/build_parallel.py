"""Simulation model of the arm with the parallel gripper (model_parallel/arm_sim.xml).

Same servos, weights and contact settings as build_model.py; only the gripper differs.
Every finger rides on two equal 32 mm arms, so it moves without turning.
"""
from pathlib import Path

from build_model import CABLE, MG90S_G, PARTS, PRINT, SHAPES, STEEL, g, main

RUBBER, SCREW, B693 = 1.2, 0.8, g(0.6)      # g/cm3, g per M3 screw, 3x8x4 mm bearing

# Measured in CAD with the arm straight up and the gripper closed.
UPRIGHT = {
    "Upper_Arm_Assembly": [(0, -2.657, 163.871), (0, -3.600, 214.878), (-5.75, -13.25, 229.05),
                           (0, -20, 244), (0, 12.9, 244), (0, 0, 124)],
    "Elbow_Pinion_Assembly": [(0, 12.774, 220), (0, 16.190, 220)],
    "Forearm_Assembly": [(0, -5.637, 288.899), (0, 0.400, 338.878), (-5.75, -9.25, 353.05), (0, -3.55, 244),
                         (0, -4.888, 244), (0, -25.7, 344), (0, -18, 344)],
}
parts = dict(PARTS)
for link, places in UPRIGHT.items():
    parts[link] = [(old[0], new, old[2]) for old, new in zip(PARTS[link], places, strict=True)]
parts["Gripper_Assembly"] = [
    (187.3, (0, 16.774, 344), PRINT), (78.4, (0, -21.85, 344), STEEL), (813.4, (0, -26.133, 344), STEEL),
    (20704.0, (0.741, -3.866, 369.964), g(20.704 * PRINT + 3 * SCREW)),
    (7046.1, (-12, -11.1, 382.878), g(MG90S_G)), (75.1, (-17.75, -20.75, 397.05), CABLE)]
parts["Left_Driver"] = [(187.3, (-12, 5.274, 388), PRINT), (3808.4, (-12, 7.769, 397.313), PRINT), (172.8, (-12, 8.7, 420), B693)]
parts["Right_Driver"] = [(3715.3, (12, 7.634, 397.595), PRINT), (285.9, (12, 8.7, 388), g(1.5)), (172.8, (12, 8.7, 420), B693)]
for side, s in (("Left", -1), ("Right", 1)):
    parts[f"{side}_Follower"] = [(1581.2, (s * 30, 7.602, 396), PRINT), (172.8, (s * 30, 8.7, 412), B693), (172.8, (s * 30, 8.7, 380), B693)]
    parts[f"{side}_Finger"] = [(5347.6, (s * 14.093, 13.612, 427.291), g(5.3476 * PRINT + 2 * SCREW)), (276.0, (s * 0.75, 11.2, 442.5), RUBBER)]

FINGER = [-0.0341, -0.0110, 0.0136]         # pad, then the wide part that holds the pivots
shapes = {**SHAPES, "Left_Finger": (1, FINGER), "Right_Finger": (1, FINGER)}
# The small arms have no contact shapes, so the simulation does not see them hit anything.
# CAD checks cover their own movement.

PARALLEL = dict(folder=Path(__file__).parent / "model_parallel", pose={}, parts=parts, shapes=shapes, tip=FINGER[:2],
                ignore=[("Gripper_Assembly", "Left_Finger"), ("Gripper_Assembly", "Right_Finger")])

if __name__ == "__main__":
    main(PARALLEL)
