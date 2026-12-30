"""Test pickup on cube positions the model has never seen, or watch it.

python test_pick.py              new positions under every condition below, model and scripted pickup
python test_pick.py old_model    the same, with another saved model added
python test_pick.py --watch      open a window and watch the model
python test_pick.py --live       the same during training, always with the newest model
python test_pick.py --grippers   the scripted pickup with the swinging and the parallel gripper
(add --parallel to any of the first four for the parallel gripper and its own model,
or --gentle to the two windows for the gentle model with its floor guard)
(add --scripted to --watch to see the hand-written pickup)
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from pick_env import EPISODE, PRACTICE, PickEnv

HERE = Path(__file__).parent
NORMAL = {"delay": 0.0, "strength": 1.0, "stiffness": 1.0, "friction": (0.6, 1.2), "size": 0.020, "camera": 0.002}
CONDITIONS = {
    "normal": {}, "servos 0.05 s late": {"delay": 0.05}, "servos 0.10 s late": {"delay": 0.10},
    "servos 0.15 s late": {"delay": 0.15}, "slippery fingers": {"friction": 0.4},
    "very slippery fingers": {"friction": 0.25}, "50 g cube": {"mass": 0.050},
    "weak, soft servos": {"strength": 0.7, "stiffness": 0.5}, "camera 5 mm off": {"camera": 0.005},
    "15 mm cube": {"size": 0.015}, "25 mm cube": {"size": 0.025},
    "everything at random": {k: PRACTICE[k] for k in ("delay", "strength", "stiffness", "friction", "size", "camera")},
}

GUARDED = {"pick_policy_gentle"}         # models trained with the floor guard run with it


class Scripted:
    """Go above the cube, down, close, lift. Uses only what the model can see."""

    def __init__(self, env):
        self.env = env

    def __call__(self, obs):
        e = self.env
        if e.steps == 0:
            self.spot = e.cube_pos() + e.camera_error
        x, y, _ = self.spot
        z, grip = ((0.06, -30) if e.steps < 22 else (0.016, -30) if e.steps < 36
                   else (0.016, 0) if e.steps < 46 else (0.08, 0))
        return (e.above(x, y, z, np.radians(grip)) - e.command) / e.turn


def trained(name="pick_policy"):
    torch.set_num_threads(1)
    model = PPO.load(HERE / name, device="cpu")
    sees = model.observation_space.shape[0]     # the first model saw 20 numbers, newer ones 25
    return lambda obs: model.predict(obs[:sees], deterministic=True)[0]


def run(env, policy, attempts=500, seed=1_000_000):
    """One row per attempt: success, first success (s), hardest tap (N), lost, cube distance and side angle."""
    rows = []
    for a in range(attempts):
        obs, _ = env.reset(seed=seed + a)       # training used seeds 0 to 127
        x, y, _ = env.cube_pos()
        good, push, lost = [], 0.0, False
        for _ in range(EPISODE):
            obs, _, lost, _, info = env.step(policy(obs))
            good.append(info["is_success"])
            push = max(push, info["push"])
            if lost:
                break
        ok = not lost and all(good[-10:])       # held high for the whole last half second
        rows.append([ok, (np.argmax(good) + 1) * 0.05 if ok else np.nan, push, lost,
                     np.hypot(x, y) * 1000, np.degrees(np.arctan2(y, x))])
    return np.array(rows, float)


def job(args):
    condition, who, attempts, gripper = args
    env = PickEnv(conditions={**NORMAL, **CONDITIONS[condition]}, gripper=gripper, guard=who in GUARDED)
    return run(env, Scripted(env) if who == "scripted" else trained(who), attempts)


def compare(whos, attempts, grippers=("swinging",)):
    jobs = [(c, w, attempts, g) for c in CONDITIONS for w in whos for g in grippers]
    with ProcessPoolExecutor(12) as pool:
        for (c, w, _, g), r in zip(jobs, pool.map(job, jobs)):
            time_ = f"{np.nanmedian(r[:, 1]):.2f} s" if r[:, 0].any() else "-"
            print(f"{c:22s} {w:16s} {g:9s} picked up {r[:, 0].mean():6.1%} of {len(r)}   time {time_:>6s}   "
                  f"knocked away {r[:, 3].mean():5.1%}   tapped table or itself {np.mean(r[:, 2] > 0.05):4.0%}, "
                  f"typical {np.median(r[:, 2]):.1f} N, worst {r[:, 2].max():.1f} N", flush=True)


def watch(env, policy, live=None):
    import mujoco.viewer
    seen = 0
    obs, _ = env.reset()
    with mujoco.viewer.launch_passive(env.model, env.data) as v:
        while v.is_running():
            t = time.time()
            obs, _, lost, over, _ = env.step(policy(obs))
            v.sync()
            if lost or over:
                obs, _ = env.reset()
                if live and live.exists() and live.stat().st_mtime != seen:
                    try:
                        seen, policy = live.stat().st_mtime, trained(live.stem)
                    except (OSError, ValueError):
                        pass        # being written right now; next attempt
            time.sleep(max(0, 0.05 - (time.time() - t)))


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    live = HERE / "pick_live.zip"
    gentle = "--gentle" in sys.argv
    gripper = "parallel" if gentle or "--parallel" in sys.argv else "swinging"
    default = "pick_policy_gentle" if gentle else "pick_policy_parallel" if gripper == "parallel" else "pick_policy"
    if "--live" in sys.argv:
        watch(PickEnv(gripper=gripper, guard=gentle), trained("pick_live"), live)
    elif "--watch" in sys.argv:
        env = PickEnv(gripper=gripper, guard=gentle)
        watch(env, Scripted(env) if "--scripted" in sys.argv else trained(*(names[:1] or [default])))
    elif "--grippers" in sys.argv:
        compare(["scripted"], 300, ("swinging", "parallel"))
    else:
        have = [default] if (HERE / f"{default}.zip").exists() else []
        compare([*dict.fromkeys(have + names), "scripted"], 300, (gripper,))
