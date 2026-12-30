"""Many ReachEnv copies spread over a few processes. Each process steps a whole group per message,
which is much faster on Windows than one process per copy. The task itself is unchanged."""
import multiprocessing as mp

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv


def _work(pipe, make, seeds):
    envs = [make() for _ in seeds]
    try:
        while True:
            actions = pipe.recv()
            if actions is None:
                break
            if isinstance(actions, str):
                pipe.send(np.stack([e.reset(seed=s)[0] for e, s in zip(envs, seeds)]))
                continue
            obs, rew, over, info = [], [], [], []
            for e, a in zip(envs, actions):
                o, r, ended, cut, i = e.step(a)
                if ended or cut:
                    i = {**i, "terminal_observation": o, "TimeLimit.truncated": cut and not ended}
                    o = e.reset()[0]
                obs.append(o); rew.append(r); over.append(ended or cut); info.append(i)
            pipe.send((np.stack(obs), np.array(rew, np.float32), np.array(over), info))
    except (EOFError, KeyboardInterrupt):
        pass


class GroupedVecEnv(VecEnv):
    def __init__(self, make, workers, per_worker, seed=0):
        probe, ctx = make(), mp.get_context("spawn")
        self.pipes, self.procs, self.workers = [], [], workers
        for w in range(workers):
            ours, theirs = ctx.Pipe()
            seeds = [seed + w * per_worker + i for i in range(per_worker)]
            p = ctx.Process(target=_work, args=(theirs, make, seeds), daemon=True)
            p.start()
            theirs.close()
            self.pipes.append(ours); self.procs.append(p)
        super().__init__(workers * per_worker, probe.observation_space, probe.action_space)

    def reset(self):
        for p in self.pipes:
            p.send("reset")
        return np.concatenate([p.recv() for p in self.pipes])

    def step_async(self, actions):
        for p, a in zip(self.pipes, np.split(actions, self.workers)):
            p.send(a)

    def step_wait(self):
        obs, rew, over, info = zip(*[p.recv() for p in self.pipes])
        return np.concatenate(obs), np.concatenate(rew), np.concatenate(over), sum(info, [])

    def close(self):
        for p in self.pipes:
            p.send(None)
        for p in self.procs:
            p.join(5)

    def get_attr(self, name, indices=None):
        return [None] * self.num_envs

    def set_attr(self, name, value, indices=None):
        raise NotImplementedError

    def env_method(self, name, *args, indices=None, **kwargs):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper, indices=None):
        return [False] * self.num_envs
