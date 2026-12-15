"""Numerical data and the frozen 5 ms event test, without the video/rendering stack."""

import json
import numpy as np

NAMES = {"foam": "Sponge", "rubber_duck_toy": "Rubber duck"}
METHODS = {
    "sdf": "CAD-SDF",
    "spring": "Spring balls",
    "hydro": "Pressure columns",
    "elastic": "Elastic kernel",
    "box": "Rigid tiles",
    "fem": "Two-body FEM",
}


def load(folder):
    meta = json.loads((folder / "run.json").read_text())
    source = folder.parent / meta.get("parent", folder.name)
    with np.load(source / "raw.npz") as data:
        z = dict(data)
    if source == folder:
        return meta, z, z["force_uvn_N"]
    with np.load(folder / "raw.npz") as child:
        return meta, z, child["force_uvn_N"]


def norm(v):
    return np.linalg.norm(v, axis=-1)


def candidates(f, threshold=None):
    """Check opposing force increments in mN for a frame-first force array."""
    if threshold is None:
        threshold = 0.1 + 0.05 * norm(f).max(axis=0)
    inc = np.diff(f, axis=0)
    left, right = inc[:-1], inc[1:]
    result = np.zeros(f.shape[:-1], bool)
    result[1:-1] = ((left * right).sum(-1) < 0) & (np.minimum(norm(left), norm(right)) > threshold)
    return result
