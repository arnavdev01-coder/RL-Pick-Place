"""Open the pick-and-place scene in the MuJoCo viewer (no learning, just look at the scene)."""
from pathlib import Path

import mujoco
import mujoco.viewer

SCENE = Path(__file__).resolve().parents[1] / "assets" / "pick_place.xml"

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)
print(f"Loaded {SCENE.name}: {model.nbody} bodies, {model.nu} actuators")
mujoco.viewer.launch(model, data)
