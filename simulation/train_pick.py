"""Train the pickup task with PPO.  Usage: python train_pick.py [steps] [output name] [--parallel] [--gentle]

--gentle continues from pick_policy_parallel with the floor guard on, and charges
for tapping the table.
"""
import os
import sys
import time
from functools import partial
from pathlib import Path

import torch
from stable_baselines3 import PPO

from grouped_env import GroupedVecEnv
from pick_env import PickEnv
from train_reach import ARMS_EACH, WORKERS, Progress

HERE = Path(__file__).parent
HARDER = {"friction": (0.25, 1.2), "mass": (0.005, 0.050)}     # the parallel gripper can hold these


class LiveProgress(Progress):
    """Also saves the model as it is now, for: python test_pick.py --live"""

    held, lift, count, taps = 0, 0.0, 0, 0

    def _on_step(self):
        for i in self.locals["infos"]:
            self.count += 1
            self.held += i["held"]
            self.taps += i["push"] > 0.05
            self.lift += i["height"] * 1000 if i["held"] else 0
        return True

    def _on_rollout_end(self):
        self.rounds += 1
        if self.rounds % 10 == 0:
            done = self.model.ep_success_buffer
            print(f"{self.num_timesteps:>9,} steps  {time.time() - self.start:4.0f} s   "
                  f"gripping {self.held / self.count:4.0%} of the time   "
                  f"lift while gripping {self.lift / max(self.held, 1):3.0f} mm   "
                  f"taps per attempt {100 * self.taps / self.count:4.1f}   "
                  f"picked up {sum(done) / max(len(done), 1):4.0%}", flush=True)
            self.held, self.lift, self.count, self.taps = 0, 0.0, 0, 0
        if self.rounds % 10 == 1:
            self.model.save(HERE / "pick_live_new")
            try:
                os.replace(HERE / "pick_live_new.zip", HERE / "pick_live.zip")
            except PermissionError:     # the live view is reading it; next time
                pass


def main():
    gentle = "--gentle" in sys.argv
    parallel = gentle or "--parallel" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    steps = int(args[0]) if args else 8_000_000 if gentle else 10_000_000
    name = args[1] if len(args) > 1 else "pick_policy_gentle" if gentle else "pick_policy_parallel" if parallel else "pick_policy"
    practice = {**HARDER, "size": (0.014, 0.025)} if gentle else HARDER
    make = partial(PickEnv, 0.25, practice, "parallel", gentle, gentle) if parallel else partial(PickEnv, 0.25)
    torch.set_num_threads(4)
    env = GroupedVecEnv(make, WORKERS, ARMS_EACH)
    model = PPO("MlpPolicy", env, n_steps=64, batch_size=1024, n_epochs=10, gamma=0.98,
                learning_rate=lambda left: (3e-4 if gentle else 5e-4) * left + 2e-5, clip_range=0.2, target_kl=0.03, ent_coef=0.002,
                policy_kwargs=dict(net_arch=[256, 128], log_std_init=-0.5), stats_window_size=500,
                seed=0, device="cpu")
    if gentle:
        model.set_parameters(HERE / "pick_policy_parallel", device="cpu")
    model.learn(steps, callback=LiveProgress())
    model.save(HERE / name)
    env.close()
    print(f"saved {name}.zip")


if __name__ == "__main__":
    main()
