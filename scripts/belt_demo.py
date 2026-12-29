"""Conveyor belt demo: a new cube every 15 s, and the belt stops for 6 s when a cube reaches the pickup zone.

The arm only holds a ready pose here (no learning yet). Events are printed as they happen.

    python scripts/belt_demo.py             # open the viewer
    python scripts/belt_demo.py --headless  # no window, print the event log only
"""
import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

SCENE = Path(__file__).resolve().parents[1] / "assets" / "pick_place.xml"

BELT_SPEED = 0.05      # m/s, cubes move toward -y
BELT_X = 0.25          # belt centre line
SPAWN_Y = 0.45         # cubes are put on the belt here
PICKUP_Y = 0.0         # belt stops when the cube reaches this y
BELT_END_Y = -0.52     # a cube that gets here has left the belt
CUBE_Z = 0.04          # cube centre height on the belt (belt top 0.02 + half a cube)
STOP_TIME = 6.0        # s the belt stays stopped
SPAWN_EVERY = 15.0     # s between new cubes
FIRST_SPAWN = 1.0      # s
N_CUBES = 8
RUN_SECONDS = 140      # length of the demo
READY_POSE = [0.0, -0.2, -0.1, 1.66, 0.0, 0.5]   # arm waits above the pickup zone

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)
data.qpos[:6] = READY_POSE
data.ctrl[:6] = READY_POSE
mujoco.mj_forward(model, data)

joint = lambda i: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"cube_{i}_joint")
cube_qpos = [model.jnt_qposadr[joint(i)] for i in range(N_CUBES)]
cube_qvel = [model.jnt_dofadr[joint(i)] for i in range(N_CUBES)]
rng = np.random.default_rng(0)

on_belt = []           # cubes currently riding the belt
belt_running = True
stop_until = 0.0
stopped_cube = None
next_cube = 0
next_spawn_t = FIRST_SPAWN
log = []


def event(msg):
    log.append((data.time, msg))
    print(f"{data.time:6.1f} s  {msg}", flush=True)


def spawn(i):
    qp = cube_qpos[i]
    yaw = rng.uniform(-np.pi, np.pi)
    data.qpos[qp:qp + 3] = [BELT_X, SPAWN_Y, CUBE_Z + 0.002]
    data.qpos[qp + 3:qp + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    data.qvel[cube_qvel[i]:cube_qvel[i] + 6] = 0
    on_belt.append(i)
    event(f"cube_{i} appears on the belt (rotation {np.degrees(yaw):.0f} deg)")


def belt_logic():
    global belt_running, stop_until, stopped_cube, next_cube, next_spawn_t
    t = data.time
    if next_cube < N_CUBES and t >= next_spawn_t:
        spawn(next_cube)
        next_cube += 1
        next_spawn_t += SPAWN_EVERY
    if not belt_running and t >= stop_until:
        belt_running = True
        event("belt restarts")
    for i in list(on_belt):
        qp, qv = cube_qpos[i], cube_qvel[i]
        x, y, z = data.qpos[qp:qp + 3]
        if z > CUBE_Z + 0.03 or abs(x - BELT_X) > 0.07:          # the arm lifted it off the belt
            on_belt.remove(i)
            event(f"cube_{i} picked up")
            continue
        if belt_running:
            if abs(y - PICKUP_Y) < 0.004 and i != stopped_cube:
                belt_running, stop_until, stopped_cube = False, t + STOP_TIME, i
                event(f"belt STOPS for cube_{i} (for {STOP_TIME:.0f} s)")
            else:
                data.qpos[qp + 1] -= BELT_SPEED * model.opt.timestep   # carry the cube at belt speed
                data.qvel[qv:qv + 6] = 0
        if y < BELT_END_Y:
            on_belt.remove(i)
            event(f"cube_{i} left the belt (nobody picked it up)")


def step():
    belt_logic()
    mujoco.mj_step(model, data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    headless = ap.parse_args().headless
    if headless:
        while data.time < RUN_SECONDS:
            step()
    else:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running() and data.time < RUN_SECONDS:
                t0 = time.time()
                step()
                viewer.sync()
                time.sleep(max(0.0, model.opt.timestep - (time.time() - t0)))
