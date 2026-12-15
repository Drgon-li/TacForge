"""Read and validate the compact 200 Hz examples without a simulator or CAD."""

from pathlib import Path
import json
import hashlib
import numpy as np
from benchmark_v4.data.sensor_contract import taxel_uv_m
from .records import candidates

DATA = Path(__file__).resolve().parent / "samples"


def read(scene, method):
    """Return one recording in SI units. The last axis is (Fu, Fv, Fn)."""
    key = f"{scene}-{method}"
    index = json.loads((DATA / "checks.json").read_text())
    if key not in index:
        raise ValueError(f"Unknown scene or method: {key}")
    path = DATA / f"{key}.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != index[key]["sha256"]:
        raise ValueError(f"Checksum mismatch: {key}")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def validate():
    from .__main__ import METHODS, SHAPES

    index = json.loads((DATA / "checks.json").read_text())
    expected = {f"{s}-{m}" for s in SHAPES for m in METHODS}
    if set(index) != expected or {p.stem for p in DATA.glob("*.npz")} != expected:
        raise ValueError("Incomplete sample matrix")
    for scene in SHAPES:
        n, fingers = (500, 1) if scene == "press" else (440, 2)
        for method in METHODS:
            z = read(scene, method)
            row = index[f"{scene}-{method}"]
            f = z["force_uvn_N"]
            np.testing.assert_equal(f.shape, (n, fingers, 80, 3))
            np.testing.assert_equal(z["rim_uvn_N"].shape, (n, fingers, 3))
            np.testing.assert_allclose(z["taxel_uv_m"], taxel_uv_m(), atol=1e-10)
            np.testing.assert_allclose(z["time_s"], np.arange(1, n + 1) / 200, rtol=0, atol=1e-12)
            if not all(np.isfinite(v).all() for v in z.values()):
                raise ValueError("Non-finite signal")
            for signal, label in ((f, "local_event_ms"), (f.sum(2), "hand_event_ms")):
                mask = candidates(1000 * signal).reshape(n, -1).any(1)
                np.testing.assert_equal(((np.flatnonzero(mask) + 1) * 5).tolist(), row[label])
            if method == "elastic":
                source = read(scene, "sdf")
                np.testing.assert_equal(z["displacement_uvn_m"].shape, f.shape)
                np.testing.assert_allclose(
                    f.sum(2) + z["rim_uvn_N"], source["force_uvn_N"].sum(2), rtol=0, atol=1e-9
                )
    return index


if __name__ == "__main__":
    rows = validate()
    print(f"Verified {len(rows)} recordings. Recorded engineering checks:")
    for key in ("operation_ok", "balance_ok", "stable_readout"):
        print(key, sum(r[key] for r in rows.values()), "/", len(rows))
