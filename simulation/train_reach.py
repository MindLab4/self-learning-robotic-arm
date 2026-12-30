"""Train the reach task with PPO.  Usage: python train_reach.py [steps] [output name]"""
import sys
import time
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from grouped_env import GroupedVecEnv
from reach_env import ReachEnv

HERE = Path(__file__).parent
WORKERS, ARMS_EACH = 16, 8      # 128 arms at once


class Progress(BaseCallback):
    """One line about every 10 rounds: how often the arm ends an episode within 10 mm."""
    rounds, start = 0, time.time()

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        self.rounds += 1
        done = self.model.ep_success_buffer
        if self.rounds % 10 == 0 and done:
            print(f"{self.num_timesteps:>9,} steps  {time.time() - self.start:4.0f} s  "
                  f"reached {sum(done) / len(done):.0%}", flush=True)


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3_000_000
    name = sys.argv[2] if len(sys.argv) > 2 else "reach_policy"
    torch.set_num_threads(4)
    env = GroupedVecEnv(ReachEnv, WORKERS, ARMS_EACH)
    model = PPO("MlpPolicy", env, n_steps=64, batch_size=1024, n_epochs=10, gamma=0.95,
                learning_rate=lambda left: 5e-4 * left + 2e-5, clip_range=0.2, target_kl=0.03,
                policy_kwargs=dict(net_arch=[128, 128], log_std_init=-0.5), stats_window_size=500,
                seed=0, device="cpu")
    model.learn(steps, callback=Progress())
    model.save(HERE / name)
    env.close()
    print(f"saved {name}.zip")


if __name__ == "__main__":
    main()
