"""Train the arm with pure RL (PPO). No demonstrations, no scripted teacher.

Usage (from the repo root):
    python scripts/train.py --stage 1 --steps 1000000
    python scripts/train.py --stage 2 --steps 1000000 --resume models/stage1
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from pickplace import SO101PickPlaceEnv

# Curriculum: the same task, made easier first.
STAGES = {
    1: dict(cells=(1,), yaw_range=0.3, offset=0.01),            # one cell, cube almost aligned
    2: dict(cells=(1,), yaw_range=3.14, offset=0.015),          # one cell, any cube rotation
    3: dict(cells=(0, 1, 2, 3), yaw_range=3.14, offset=0.015),  # all four cells of layer 1
}


class Report(BaseCallback):
    """Prints one summary line every `every` steps (the progress bar shows the percentage)."""

    def __init__(self, every=50_000):
        super().__init__()
        self.every, self.next_at = every, every

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        if self.num_timesteps >= self.next_at and len(self.model.ep_info_buffer) > 0:
            buf = self.model.ep_info_buffer
            win = sum(e.get("is_success", 0) for e in buf) / len(buf)
            rew = sum(e["r"] for e in buf) / len(buf)
            print(f"  steps {self.num_timesteps:>9,} | success rate {win:5.1%} | mean episode reward {rew:6.2f}", flush=True)
            self.next_at += self.every


def make_env(stage):
    def _f():
        return Monitor(SO101PickPlaceEnv(**STAGES[stage]), info_keywords=("is_success",))
    return _f


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=int, default=1, choices=STAGES)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--resume", default=None, help="model prefix of the previous stage, e.g. models/stage1")
    p.add_argument("--envs", type=int, default=min(8, os.cpu_count() or 2))
    a = p.parse_args()

    os.makedirs("models", exist_ok=True)
    venv = SubprocVecEnv([make_env(a.stage) for _ in range(a.envs)])
    if a.resume:
        venv = VecNormalize.load(a.resume + "_vecnorm.pkl", venv)
        venv.training = True
        model = PPO.load(a.resume, env=venv)
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        model = PPO("MlpPolicy", venv, n_steps=512, batch_size=512, n_epochs=10, learning_rate=3e-4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
                    policy_kwargs=dict(net_arch=[256, 256]), tensorboard_log="./logs", verbose=0)
    ckpt = CheckpointCallback(save_freq=max(100_000 // a.envs, 1), save_path="models/checkpoints",
                              name_prefix=f"stage{a.stage}")
    model.learn(total_timesteps=a.steps, callback=[ckpt, Report()], reset_num_timesteps=not a.resume, progress_bar=True)
    out = f"models/stage{a.stage}"
    model.save(out)
    venv.save(out + "_vecnorm.pkl")
    print("saved", out)


if __name__ == "__main__":
    main()