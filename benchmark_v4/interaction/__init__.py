"""Three-axis actuation and object-centric readout for deformable contact."""

from pathlib import Path
import os, json, hashlib
import numpy as np

DATA = Path(__file__).parent / "samples"
ASSETS = Path(os.environ.get("TACTILE_ASSETS", Path(__file__).resolve().parents[1] / "assets/actuators"))
CACHE = Path(os.environ.get("TACTILE_CACHE", Path(__file__).resolve().parents[1] / "outputs/interaction"))
ROBOTS = ("op3", "xhand1", "leap", "m3025", "o10", "tesollo")
METHODS = ("sdf", "hydro", "spring", "object")
OBJECTS = ("sponge", "duck")


def read(robot, scene, method):
    """Load a verified 200 Hz record. Site force is on the sensor, in local UVN."""
    if robot not in ROBOTS or scene not in OBJECTS or method not in METHODS:
        raise ValueError((robot, scene, method))
    key = f"{robot}-{scene}-{method}"
    meta = json.loads((DATA / "index.json").read_text())[key]
    path = DATA / (key + ".npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError(f"{key}: checksum mismatch")
    with np.load(path, allow_pickle=False) as a:
        z = dict(a)
    F = z["force_uvn_N"]
    if F.shape != (440, meta["channels"], 3) or not all(np.all(np.isfinite(v)) for v in z.values()):
        raise ValueError(f"{key}: invalid force array")
    np.testing.assert_allclose(z["time_s"], np.arange(1, 441) * 0.005, rtol=0, atol=1.0e-12)
    if method == "object":
        np.testing.assert_allclose(
            z["object_world_N"],
            z["active_object_net_world_N"] + z["rim_object_net_world_N"],
            atol=1e-10,
            rtol=0.0,
        )
    return z
