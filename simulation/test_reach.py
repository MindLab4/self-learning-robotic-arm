"""Test a trained reach model on targets it has never seen, or watch it.

python test_reach.py            500 new targets, compared with an arm that does not move
python test_reach.py --watch    open a window and watch it work
"""
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from reach_env import CLOSE, EPISODE, ReachEnv

HERE = Path(__file__).parent


def run(policy, episodes=500, seed=1_000_000):
    env, ends, first, touched, misses = ReachEnv(), [], [], 0, []
    for e in range(episodes):
        obs, _ = env.reset(seed=seed + e)       # training used seeds 0 to 15
        dist, touch = [], False
        for _ in range(EPISODE):
            obs, _, _, _, info = env.step(policy(obs))
            dist.append(info["distance"])
            touch |= info["touching"]
        ends.append(np.max(dist[-10:]))         # worst of the last half second
        touched += touch
        inside = np.array(dist) < CLOSE
        if ends[-1] < CLOSE:
            first.append((np.argmax(inside) + 1) * 0.05)
        else:
            misses.append((ends[-1] * 1000, env.target * 1000))
    ends = np.array(ends) * 1000
    print(f"  reached and stayed within {CLOSE * 1000:.0f} mm: {np.mean(ends < CLOSE * 1000):.1%}")
    print(f"  error: middle {np.median(ends):.1f} mm, 95% under {np.percentile(ends, 95):.1f} mm, worst {ends.max():.0f} mm")
    print(f"  attempts that touched the arm itself or the floor: {touched / episodes:.1%}")
    if first:
        print(f"  time to get there: middle {np.median(first):.2f} s")
    return misses


def watch(policy):
    import mujoco.viewer
    env = ReachEnv()
    obs, _ = env.reset()
    with mujoco.viewer.launch_passive(env.model, env.data) as v:
        while v.is_running():
            t = time.time()
            obs, _, _, over, _ = env.step(policy(obs))
            v.sync()
            if over:
                obs, _ = env.reset()
            time.sleep(max(0, 0.05 - (time.time() - t)))


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    model = PPO.load(HERE / (names[0] if names else "reach_policy"), device="cpu")
    policy = lambda obs: model.predict(obs, deterministic=True)[0]
    if "--watch" in sys.argv:
        watch(policy)
    else:
        print("Trained model:")
        for err, target in run(policy)[:8]:
            print(f"    missed by {err:.0f} mm at target {target.round(0)} mm")
        print("Arm that does not move:")
        run(lambda obs: np.zeros(4), 200)
