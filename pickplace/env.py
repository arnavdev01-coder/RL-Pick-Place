"""
SO-101 pick-and-place environment (one 6 s episode per cube).

Episode: a 4 cm cube is already stopped in the pickup zone with a random rotation and a small
position offset. The arm has 6 s (150 steps at 25 Hz) to pick it up and put it in the target
cell of the 2x2x2 container.

Action  (5 numbers, each in [-1, 1])
    0..2  move the pinch point by dx, dy, dz  (max 2 cm per step)
    3     rotate the wrist (wrist_roll)       (max 0.15 rad per step)
    4     gripper:  -1 = closed ... +1 = fully open

Observation (31 numbers)
    6 joint angles, 6 joint speeds, pinch point (3), cube position (3), cube quaternion (4),
    cube minus pinch point (3), target position (3), time left (1, from 1 down to 0),
    cube angle to the container walls (1), jaw angle to the cube faces (1)

Reward: potential-based shaping (the arm is paid for progress, never for sitting in a state),
a one-off cost for bumping cubes already placed, and a large bonus for a finished placement.
"""
import os

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

SCENE_XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "pick_place.xml")

# fixed layout of the scene (see pick_place.xml)
PICKUP_XY = np.array([0.25, 0.0])
CUBE_REST_Z = 0.0405          # cube centre when it lies on the belt or on the container floor
LAYER_Z = (0.04, 0.08)        # cube centre height for layer 1 and layer 2
HOME_Q = np.array([0.0, -0.2, -0.1, 1.66, 0.0, 0.9])
G_CLOSED, G_OPEN = -0.17, 0.9
GAMMA_SHAPING = 0.99
# Order in which the container is filled: starts at the cell farthest from the arm and goes clockwise
# (seen from above, x to the right, y up): cell 1, 0, 2, 3 for layer 1, then the same for layer 2 (5, 4, 6, 7).
FILL_ORDER = (1, 0, 2, 3, 5, 4, 6, 7)
YAW_TOL = 0.14                # a placed cube must be within 8 degrees of parallel to the container walls
WORKSPACE_LO = np.array([-0.10, -0.35, 0.035])
WORKSPACE_HI = np.array([0.45, 0.30, 0.12])


class SO101PickPlaceEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 25}

    def __init__(self, render_mode=None, cells=(0, 1, 2, 3), yaw_range=np.pi,
                 offset=0.015, episode_seconds=6.0, frame_skip=8, sequential=False):
        super().__init__()
        self.render_mode = render_mode
        self.cells = tuple(cells)
        self.yaw_range = yaw_range
        self.offset = offset
        self.sequential = sequential      # True: targets follow FILL_ORDER one after another
        self.fill_count = 0

        self.model = mujoco.MjModel.from_xml_path(SCENE_XML)
        self.data = mujoco.MjData(self.model)
        self._ik = mujoco.MjData(self.model)          # scratch copy used only for kinematics
        self.frame_skip = frame_skip
        self.dt = self.model.opt.timestep * frame_skip
        self.max_steps = int(round(episode_seconds / self.dt))

        m = self.model
        name2id = lambda typ, n: mujoco.mj_name2id(m, typ, n)
        O = mujoco.mjtObj
        self.ctrl_lo = m.actuator_ctrlrange[:, 0].copy()
        self.ctrl_hi = m.actuator_ctrlrange[:, 1].copy()
        self.cube_body = name2id(O.mjOBJ_BODY, "cube_0")
        self.cube_qadr = m.jnt_qposadr[m.body_jntadr[self.cube_body]]
        self.cube_vadr = m.jnt_dofadr[m.body_jntadr[self.cube_body]]
        self.cube_geom = name2id(O.mjOBJ_GEOM, "cube_0_geom")
        self.fa = name2id(O.mjOBJ_GEOM, "fixed_jaw_sph_tip1")
        self.ma = name2id(O.mjOBJ_GEOM, "moving_jaw_sph_tip1")
        self.site = name2id(O.mjOBJ_SITE, "gripperframe")
        self.grip_body = name2id(O.mjOBJ_BODY, "gripper")
        self.jaw_body = name2id(O.mjOBJ_BODY, "moving_jaw_so101_v1")
        self.base_xy = np.array([0.0388, 0.0])
        self.cell_sites = [name2id(O.mjOBJ_SITE, f"cell_{i}") for i in range(4)]
        self.fixed_jaw_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.grip_body}
        self.moving_jaw_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.jaw_body}

        self.action_space = spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(31,), dtype=np.float32)

        self.max_move, self.max_roll = 0.02, 0.15
        self._viewer = None
        self._renderer = None

    # ------------------------------------------------------------------ kinematics helpers
    def _pinch(self, d):
        """Pinch point = middle of the two jaw tips."""
        return 0.5 * (d.geom_xpos[self.fa] + d.geom_xpos[self.ma])

    def _features(self, q4, g, roll, r_hat):
        d = self._ik
        d.qpos[:4] = q4
        d.qpos[4] = roll
        d.qpos[5] = g
        mujoco.mj_kinematics(self.model, d)
        p = self._pinch(d)
        v = d.site_xpos[self.site] - d.xpos[self.grip_body]
        v = v / np.linalg.norm(v)
        # last feature is zero when the gripper points straight down
        return np.array([p[0], p[1], p[2], v[0] * r_hat[0] + v[1] * r_hat[1]])

    def _solve_ik(self, target, q4, g, roll):
        """A few damped least-squares steps: pinch point -> target, gripper pointing down."""
        q = q4.copy()
        lo, hi = self.ctrl_lo[:4], self.ctrl_hi[:4]
        d = self._ik
        for _ in range(4):
            d.qpos[:4] = q
            d.qpos[4] = roll
            d.qpos[5] = g
            mujoco.mj_kinematics(self.model, d)
            r = self._pinch(d)[:2] - self.base_xy
            r_hat = r / (np.linalg.norm(r) + 1e-9)
            f0 = self._features(q, g, roll, r_hat)
            err = np.r_[target - f0[:3], 0.0 - f0[3]]
            if np.linalg.norm(err[:3]) < 1e-3 and abs(err[3]) < 0.02:
                break
            J = np.zeros((4, 4))
            for j in range(4):
                dq = q.copy()
                dq[j] += 1e-4
                J[:, j] = (self._features(dq, g, roll, r_hat) - f0) / 1e-4
            W = np.diag([1.0, 1.0, 1.0, 0.3])
            step = J.T @ np.linalg.solve(J @ W @ J.T + 1e-4 * np.eye(4), W @ err)
            q = np.clip(q + np.clip(step, -0.3, 0.3), lo, hi)
        return q

    # ------------------------------------------------------------------ gym API
    def _target_cell(self, cell):
        layer, c = divmod(cell, 4)
        xy = self.data.site_xpos[self.cell_sites[c]][:2].copy()
        return np.array([xy[0], xy[1], LAYER_Z[layer]]), layer

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        rng = self.np_random

        q0 = HOME_Q + np.r_[rng.uniform(-0.05, 0.05, 4), 0.0, 0.0]
        d.qpos[:6] = q0
        d.ctrl[:6] = q0
        mujoco.mj_forward(m, d)

        allowed = [c for c in FILL_ORDER if c in self.cells]
        if self.sequential:
            self.cell = allowed[self.fill_count % len(allowed)]
            self.fill_count += 1
        else:
            self.cell = int(rng.choice(allowed))
        self.target, layer = self._target_cell(self.cell)
        # cells that come earlier in the fill order already hold a cube (cubes 1, 2, 3 ...)
        self.pre_qa = []
        self.prev_disp = 0.0
        for k, c in enumerate(FILL_ORDER[:FILL_ORDER.index(self.cell)]):
            lay, ci = divmod(c, 4)
            body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"cube_{k + 1}")
            qa = m.jnt_qposadr[m.body_jntadr[body]]
            xy = d.site_xpos[self.cell_sites[ci]][:2]
            d.qpos[qa:qa + 7] = [xy[0], xy[1], LAYER_Z[lay] + 0.0005, 1, 0, 0, 0]
            self.pre_qa.append(qa)

        yaw = rng.uniform(-self.yaw_range, self.yaw_range)
        off = rng.uniform(-self.offset, self.offset, 2)
        a = self.cube_qadr
        d.qpos[a:a + 7] = [PICKUP_XY[0] + off[0], PICKUP_XY[1] + off[1], CUBE_REST_Z,
                           np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(m, d)
        for _ in range(40):                       # let everything settle
            mujoco.mj_step(m, d)
        self.pre_xy0 = [d.qpos[q:q + 2].copy() for q in self.pre_qa]   # where the already-placed cubes sit

        self.ee_target = self._pinch(d).copy()
        self.roll_cmd = float(d.ctrl[4])
        self.grip_cmd = float(d.ctrl[5])
        self.steps = 0
        self.hold = 0
        self.was_lifted = False
        self.got_grasp = False
        cube = d.qpos[a:a + 3]
        ee = self._pinch(d)
        yw, ae = self._cube_angles()
        g0 = all(self._contacts())
        self.prev_phi = self._phi(np.linalg.norm(cube - ee), g0, 0.0, np.linalg.norm(cube[:2] - self.target[:2]),
                                  cube[2] - self.target[2], yw, 1 - abs(ae) / (np.pi / 4),
                                  np.clip((d.qpos[5] - G_CLOSED) / (G_OPEN - G_CLOSED), 0, 1), False)
        return self._obs(), {"cell": self.cell}

    def _phi(self, dist_ee, grasped, lift_h, d_xy, dz, yaw_wall, align, open_frac, in_cell):
        """Progress score of a situation (0 = nothing done ... ~30 = cube released in its cell)."""
        reach = 1 - np.tanh(8 * dist_ee)
        phi = 2.0 * reach + 3.0 * align * reach                          # pinch point at the cube, claw turned to match the cube's faces
        if grasped:
            gate = np.clip((lift_h - 0.1) / 0.2, 0, 1)                   # 0 on the belt ... 1 once clearly lifted
            phi += 3.0 + 4.0 * min(lift_h / 0.4, 1.0)                    # holding it, lifted
            phi += gate * (4.0 * (1 - np.tanh(2.5 * d_xy))               # carried towards the cell
                           + 2.0 * (1 - abs(yaw_wall) / (np.pi / 4)))    # turned parallel to the walls
            if d_xy < 0.04:
                phi += 4.0 * (1 - np.tanh(10 * abs(dz)))                 # lowered into the cell
        if in_cell:
            phi += 6.0 + 3.0 * open_frac                                 # resting in the cell, claw opening
        return phi

    def _contacts(self):
        d = self.data
        fixed = moving = False
        for i in range(d.ncon):
            c = d.contact[i]
            pair = {c.geom1, c.geom2}
            if self.cube_geom in pair:
                other = (pair - {self.cube_geom}).pop() if len(pair) == 2 else None
                fixed |= other in self.fixed_jaw_geoms
                moving |= other in self.moving_jaw_geoms
        return fixed, moving

    def _cube_angles(self):
        """(cube yaw vs the container walls, jaw direction vs the cube's faces), both in radians, modulo 90 deg."""
        d, a = self.data, self.cube_qadr
        qw, qx, qy, qz = d.qpos[a + 3:a + 7]
        cube_yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy ** 2 + qz ** 2))
        yaw_wall = (cube_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
        jaw = d.geom_xpos[self.ma][:2] - d.geom_xpos[self.fa][:2]
        if np.linalg.norm(jaw) > 1e-4:
            align_err = (np.arctan2(jaw[1], jaw[0]) - cube_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
        else:
            align_err = np.pi / 4
        return yaw_wall, align_err

    def _obs(self):
        d = self.data
        a = self.cube_qadr
        cube = d.qpos[a:a + 3]
        ee = self._pinch(d)
        left = 1.0 - self.steps / self.max_steps
        return np.concatenate([d.qpos[:6], d.qvel[:6], ee, cube, d.qpos[a + 3:a + 7],
                               cube - ee, self.target, [left], self._cube_angles()]).astype(np.float32)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        d, m = self.data, self.model

        # each action is a small step from where the gripper actually is (no integrator, no wind-up)
        self.ee_target = np.clip(self._pinch(d) + action[:3] * self.max_move, WORKSPACE_LO, WORKSPACE_HI)
        self.roll_cmd = float(np.clip(self.roll_cmd + action[3] * self.max_roll, self.ctrl_lo[4], self.ctrl_hi[4]))
        self.grip_cmd = G_CLOSED + (action[4] + 1) / 2 * (G_OPEN - G_CLOSED)
        q4 = self._solve_ik(self.ee_target, d.qpos[:4].copy(), d.qpos[5], d.qpos[4])
        d.ctrl[:4] = q4
        d.ctrl[4] = self.roll_cmd
        d.ctrl[5] = self.grip_cmd
        for _ in range(self.frame_skip):
            mujoco.mj_step(m, d)
        self.steps += 1

        a = self.cube_qadr
        cube = d.qpos[a:a + 3]
        ee = self._pinch(d)
        speed = np.linalg.norm(d.qvel[self.cube_vadr:self.cube_vadr + 3])
        fixed, moving = self._contacts()
        grasped = fixed and moving
        lifted = cube[2] > CUBE_REST_Z + 0.01
        self.was_lifted |= lifted

        dist_ee = np.linalg.norm(cube - ee)

        # jaw alignment (jaws vs the cube's faces) and cube alignment (cube vs the container walls),
        # both measured modulo 90 degrees because a cube looks the same every 90 degrees
        yaw_wall, align_err = self._cube_angles()
        disp = max([float(np.linalg.norm(d.qpos[q:q + 2] - x0)) for q, x0 in zip(self.pre_qa, self.pre_xy0)] or [0.0])
        align = 1.0 - abs(align_err) / (np.pi / 4)          # 1 = aligned ... 0 = 45 degrees off
        d_xy = np.linalg.norm(cube[:2] - self.target[:2])
        lift_h = np.clip((cube[2] - CUBE_REST_Z) / 0.05, 0, 1)
        in_cell = d_xy < 0.02 and abs(cube[2] - self.target[2]) < 0.015 and abs(yaw_wall) < YAW_TOL
        self.hold = self.hold + 1 if (in_cell and speed < 0.05) else 0
        success = self.hold >= 5 and d.qpos[5] > 0.4        # cube resting in the cell, gripper released
        fell = cube[2] < 0.03
        open_frac = np.clip((d.qpos[5] - G_CLOSED) / (G_OPEN - G_CLOSED), 0, 1)

        # ---- reward = progress only (potential-based shaping): the arm is paid for *improving* a progress score,
        # never for sitting in a state, so hovering or holding the cube still earns nothing.
        phi = self._phi(dist_ee, grasped, lift_h, d_xy, cube[2] - self.target[2], yaw_wall, align, open_frac, in_cell)
        reward = GAMMA_SHAPING * phi - self.prev_phi - 0.01 - 0.0005 * float(np.sum(action ** 2))
        self.prev_phi = phi
        reward -= 2.0 * max(disp - self.prev_disp, 0.0) / 0.01           # one-off cost for each new bump of a placed cube
        self.prev_disp = disp
        self.got_grasp |= grasped
        terminated = bool(success or fell)
        truncated = self.steps >= self.max_steps
        if success:   # worth more than holding the cube until the end, and earlier is better
            reward += 50.0 + 9.0 * (self.max_steps - self.steps)
        if fell:
            reward -= 1.0

        info = {"is_success": bool(success), "cell": self.cell, "grasped": bool(grasped),
                "align_err_deg": float(np.degrees(align_err)), "align": float(align),
                "yaw_err_deg": float(np.degrees(yaw_wall)), "neighbor_disp_cm": disp * 100}
        if self.render_mode == "human":
            self.render()
        return self._obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------ rendering
    def render(self):
        if self.render_mode == "human":
            if self._viewer is None:
                import mujoco.viewer
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
        elif self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, 480, 640)
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [0.15, -0.05, 0.05]
            cam.distance, cam.azimuth, cam.elevation = 1.0, 140, -35
            self._renderer.update_scene(self.data, cam)
            return self._renderer.render()

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None