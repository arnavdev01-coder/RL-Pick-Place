"""Watch a trained policy (or just print its success rate).

    python scripts/watch.py --stage 1 --model models/stage1               # half speed
    python scripts/watch.py --stage 1 --model models/stage1 --speed 0.25  # 4x slower
    python scripts/watch.py --stage 1 --model models/stage1 --no-render --episodes 50
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from pickplace import SO101PickPlaceEnv
from scripts.train import STAGES

STEP_SECONDS = 0.04   # one environment step = 0.04 s of simulated time (25 steps per second)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=int, default=1, choices=STAGES)
    p.add_argument("--model", default="models/stage1")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--no-render", action="store_true")
    p.add_argument("--speed", type=float, default=0.5, help="1 = real time, 0.5 = half speed, 0.25 = 4x slower")
    a = p.parse_args()

    render = None if a.no_render else "human"
    venv = DummyVecEnv([lambda: SO101PickPlaceEnv(render_mode=render, sequential=(a.stage == 3), **STAGES[a.stage])])
    venv = VecNormalize.load(a.model + "_vecnorm.pkl", venv)
    venv.training, venv.norm_reward = False, False
    model = PPO.load(a.model)

    wins = 0
    for ep in range(a.episodes):
        obs = venv.reset()
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, info = venv.step(action)
            if render:
                time.sleep(STEP_SECONDS / a.speed)
            if done[0]:
                break
        ok = bool(info[0].get("is_success", False))
        wins += ok
        print(f"episode {ep + 1}: {'SUCCESS' if ok else 'fail'}")
    print(f"success rate: {wins}/{a.episodes}")


if __name__ == "__main__":
    main()