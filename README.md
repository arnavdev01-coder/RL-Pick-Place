# RL-Pick-Place

A robotic arm learns, purely by reinforcement learning (PPO), to pick randomly oriented cubes
off a conveyor belt and pack them into a small container. Simulated in MuJoCo.

> **Status: work in progress.** This repository is being built step by step.

## The task

- Arm: SO-101 (6 actuators) from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
- Objects: 4 cm cubes, random orientation
- Conveyor: stops for 6 s when a cube reaches the pickup zone; a new cube appears every 15 s
- Container: 2 x 2 x 2 (8 cubes), filled in a fixed order, each cube aligned with the container walls
- Learning: PPO (Stable-Baselines3) from reward only. No demonstrations, no scripted teacher.

## Setup

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Repository layout

```
assets/so101/   SO-101 model (third-party, see its LICENSE)
```

More folders (environment, training scripts, results) are added as the project grows.

## Credits

SO-101 model: MuJoCo Menagerie, Apache-2.0 (see `assets/so101/LICENSE`).