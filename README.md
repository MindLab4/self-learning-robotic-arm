<img src="assets/self-learning-arm.svg" width="100%" alt="An orange robotic arm lifting a red block, beside a chart whose line climbs as the arm learns">

# Self-Learning Robotic Arm

A 3D-printed arm that teaches itself to pick things up. It has four joints and a parallel gripper, all driven by hobby servos. Instead of being programmed move by move, it practised in a simulator until it could reach a cube, grip it and lift it.

A [MindLab](https://github.com/MindLab4) project, winter 2026. Designed in SolidCraft, simulated in MuJoCo and trained with reinforcement learning.

## See it work

<a href="media/demo.mp4"><img src="media/pick-up.gif" width="100%" alt="The trained arm reaching down, gripping a small blue cube and lifting it"></a>

The trained arm picking up a cube in simulation. [Watch in full quality](media/demo.mp4)

### Before and after training

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="media/before-training.gif" width="100%" alt="The untrained arm moving about without reaching the cube">
      <p>Before training: it moves at random and misses the cube.</p>
    </td>
    <td width="50%" valign="top">
      <img src="media/after-training.gif" width="100%" alt="The trained arm gripping the cube and lifting it">
      <p>After training: it goes straight to the cube, grips it and lifts it.</p>
    </td>
  </tr>
</table>

### The design

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="media/cad-design.png" width="100%" alt="The complete arm standing upright in the CAD program">
      <p>The complete arm in SolidCraft, with its motors in place.</p>
    </td>
    <td width="50%" valign="top">
      <img src="media/assembly.gif" width="100%" alt="The parts of the arm coming together one by one">
      <p>How the main sections fit together.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="media/gripper.gif" width="100%" alt="Two white fingers opening and closing, driven by a pair of yellow gears">
      <p>One motor drives both fingers through a pair of gears, and they stay parallel.</p>
    </td>
    <td width="50%" valign="top">
      <img src="media/close-up.gif" width="100%" alt="Close-up of the gripper closing on the cube and lifting it">
      <p>The grip up close, in slow motion.</p>
    </td>
  </tr>
</table>

**See the parts in 3D:** open any file in [`stl/`](stl) and GitHub shows it as a model you can turn with the mouse. Try the [turret](stl/Turret.stl), the [upper arm](stl/Upper_Arm.stl) or the [gripper frame](stl/Gripper_Frame.stl).

> [!NOTE]
> The clips and results on this page are from simulation. The real arm has not been built yet, so there are
> no photos of it, and part fit and strength are untested.

## What's in this repository

| Folder or file | Contents |
|---|---|
| `design/` | The CAD design, opens in SolidCraft |
| `stl/` | The 18 printable parts, already turned flat for printing |
| `media/` | The pictures and clips on this page |
| `simulation/` | MuJoCo models, training and test scripts, trained models |
| `Robot Arm Shopping List.xlsx` | Shopping list with prices to fill in |

The STL files inside `simulation/` are joined shapes for the simulator. **Print only the ones in `stl/`.**

## Parts

| Type | Items |
|---|---|
| Servos | 1 × MG996R (shoulder), 4 × MG90S (base, elbow, wrist, gripper) |
| Bearings | 2 × 6806, 2 × 608, 4 × 625, 6 × 693 (4 mm wide), 1 × 623 |
| Bolts with lock nuts | M8 × about 90 mm, M5 × 60 mm, M5 × 25 mm |
| Screws | 4 × M3×10 and 3 × M3×12 button heads |
| Spacer | Steel, for M5, 8 mm outside, 2.7 mm long |

Suggested electronics (not part of the design): Arduino Uno or ESP32, PCA9685 servo driver, 5 V 10 A supply.

## Printing

- PLA, 0.4 mm nozzle, 0.20 mm layers, 4 walls, 5 mm outer brim.
- Supports for `Upper_Arm`, `Turret`, `Forearm` and `Gripper_Frame`. Check the preview for `Base` and `Base_Cap`.
- Grip pads in TPU, or cut from a 1 mm rubber sheet.
- Start with `Gripper_Frame` (MG90S) and `Turret` (MG996R) to check that your servos fit.

## Try it

Made with Python 3.12 on Windows.

```
cd simulation
pip install -r requirements.txt
python test_pick.py --watch --parallel --gentle
```

| Command | What it does |
|---|---|
| `python test_arm.py` | Checks the arm model: load, movement, gripping |
| `python test_reach.py` | Tests the reach model on 500 new targets |
| `python test_pick.py --parallel pick_policy_gentle` | Tests cube pickup under 12 conditions |
| `python train_pick.py` | Trains the pickup task; options are at the top of the file |

### Results in simulation

| Test | Result |
|---|---|
| Arm model checks | 8 of 8 passed |
| Reach a target and stay within 10 mm | 93.2% of 500 new targets |
| Pick up a cube, final model (`pick_policy_gentle.zip`) | 100% of 300 in normal conditions, 99.3% in the hardest condition (15 mm cube) |

Servo friction and motor inertia in the simulation are guesses, and servo strength comes from datasheets.
Replace them in `build_model.py` once real parts have been measured.

Training writes its model into `simulation/`, so give it a new output name to keep the included ones.
