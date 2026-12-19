"""One three-axis vector per sensing site. Rows of axes map pad to site."""

from pathlib import Path
import numpy as np
import json
from . import op3

VERSION = "site-uvn-1"


def hand_axis(surface, ball):
    n = np.asarray(ball["normal"], float)
    n = n / np.linalg.norm(n)
    v = np.cross(n, np.asarray(surface["site_rotation"])[:, 0])
    v /= np.linalg.norm(v)
    return np.stack((np.cross(v, n), v, n))


def layout(robot, rigid):
    if robot == "op3":
        return (
            np.tile(op3.layout(), (2, 1)),
            np.tile(np.eye(3), (160, 1, 1)),
            np.repeat([0, 1], 80),
            np.arange(160),
        )
    if robot == "m3025":
        from . import m3025

        return m3025.layout()
    if robot == "xhand1":
        from . import xhand1

        return xhand1.layout(rigid)
    if robot == "leap":
        from . import leap

        return leap.layout(rigid)
    if robot == "tesollo":
        from . import tesollo

        return tesollo.layout(rigid)
    from . import o10

    hand = o10.model()
    rows = []
    for j, key in enumerate(range(6) if rigid else [0, 4]):
        s = hand.surfaces[key]
        for b in s["balls"]:
            axes = hand_axis(s, b)
            center = np.array(b["position"]) + axes[2] * (b["radius"] if rigid else 0.0006)
            if not rigid:
                _, T = hand.mounts[j]
                axes = axes @ T[:3, :3]
                center = (center - T[:3, 3]) @ T[:3, :3]
            rows.append((center, axes, j, b["global_index"]))
    return tuple(map(np.array, zip(*rows)))


def standardize(meta, z):
    if meta.get("readout") == VERSION:
        return
    robot = meta["robot"]
    if robot == "op3" and meta.get("tip") != op3.REV:
        raise ValueError("Check OP3 revision")
    rigid = False
    centers, axes, ids, global_ids = layout(robot, rigid)
    src = z["force_uvn_N"].reshape(len(z["time_s"]), len(ids), 3)
    if rigid:
        np.testing.assert_array_equal(ids, z["pad_index"])
        np.testing.assert_allclose(axes, z["axes"], atol=1.0e-10)
        values = src
    else:
        if "global_ids" in z:
            np.testing.assert_array_equal(global_ids, z["global_ids"])
        np.testing.assert_allclose(z["taxel_uv_m"], centers[: len(z["taxel_uv_m"]), :2], atol=1e-8)
        values = np.einsum("tni,nji->tnj", src, axes)
        np.testing.assert_allclose(np.einsum("tni,nij->tnj", values, axes), src, atol=1e-12, rtol=0.0)
    z.pop("taxel_uv_m", None)
    z.update(axes=axes, pad_index=ids, global_ids=global_ids, taxel_xyz_m=centers, force_uvn_N=values)
    meta.update(
        readout=VERSION,
        force="mean reaction on each taxel in its own U,V,N axes, N outward, 5 ms, newtons",
        channels=len(ids),
    )


def convert(folder):
    folder = Path(folder)
    path = folder / "run.json"
    meta = json.loads(path.read_text())
    if meta.get("readout") == VERSION:
        return
    file = folder / "review.npz"
    if not file.exists():
        file = folder / "raw.npz"
    with np.load(file) as data:
        z = dict(data)
    standardize(meta, z)
    temp = file.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **z)
    temp.replace(file)
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
