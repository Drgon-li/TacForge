"""Passive object-centric reconstruction. No additional dynamics step."""

import numpy as np
from .topology import surface, distribute
from . import CACHE


def reconstruct(z, d, robot, rigid):
    off = d["offset"]
    pad = z["pad_index"]
    xyz = z["taxel_xyz_m"]
    axes = z["axes"]
    groups = [np.where(pad == j)[0] for j in np.unique(pad)]
    surfaces, topology = zip(
        *(
            surface(
                xyz[i],
                axes[i],
                robot,
                rigid,
                j,
                CACHE,
            )
            for j, i in enumerate(groups)
        )
    )
    T = len(z["time_s"])
    assert len(off) == T + 1 and off[0] == 0 and off[-1] == len(d["obs"]) and np.all(np.diff(off) >= 0)
    assert np.isin(d["pad"], np.arange(len(groups))).all() and np.isin(d["rim"], [0, 1]).all()
    F = np.zeros((T, len(pad), 3))
    W = np.zeros((T, len(groups), 3))
    M, R, L, U, RM, unresolved, C, hand_moment = [np.zeros_like(W) for _ in range(8)]
    for k in range(T):
        s = slice(off[k], off[k + 1])
        for j, i in enumerate(groups):
            mask = d["pad"][s] == j
            if not mask.any():
                continue
            v = d["obs"][s][mask]
            rim = d["rim"][s][mask].astype(bool)
            assert np.isfinite(v).all() and (v[:, 6, 0] > 0).all()
            W[k, j] = v[:, 1].sum(0)
            M[k, j] = v[:, 5].sum(0)
            hand_moment[k, j] = -v[:, 4].sum(0, dtype=np.float64)
            C[k, j] = v[:, 3].sum(0) / v[:, 6, 0].sum()
            R[k, j] = v[rim, 1].sum(0)
            L[k, j] = v[rim, 0].sum(0)
            RM[k, j] = v[rim, 4].sum(0)
            v = v[~rim]
            U[k, j] = v[:, 0].sum(0)
            if not len(v):
                continue
            x = v[:, 2] / v[:, 6, :1]
            cart = distribute(surfaces[j], x, -v[:, 0])
            F[k, i] = np.einsum("nij,nj->ni", axes[i], cart)
            unresolved[k, j] = -v[:, 4].sum(0) - np.cross(xyz[i], cart).sum(0)
    # Force on the solid, torque about fixed world zero and end-of-window COM.
    net = W.sum(1)
    return topology, dict(
        force_uvn_N=F,
        hand_moment_pad_Nm=hand_moment,
        active_object_world_N=W - R,
        active_object_net_world_N=(W - R).sum(1),
        rim_object_net_world_N=R.sum(1),
        object_world_N=net,
        object_by_pad_world_N=W,
        object_moment_origin_Nm=M.sum(1),
        object_moment_com_Nm=M.sum(1) - np.cross(z["com_m"], net),
        object_by_pad_moment_origin_Nm=M,
        object_load_center_world_m=C,
        active_object_in_pad_N=U,
        rim_object_world_N=R,
        rim_object_in_pad_N=L,
        rim_object_moment_pad_Nm=RM,
        unresolved_hand_moment_pad_Nm=unresolved,
    )


def reconstruct_run(folder):
    """Derive a separate file from the same SDF trajectory, once."""
    from pathlib import Path

    root = Path(folder)
    import json

    meta = json.loads((root / "run.json").read_text())
    if not meta.get("object_side") or meta["method"] != "sdf":
        raise ValueError("An SDF run with the object contact recorder enabled is required")
    with np.load(root / "raw.npz") as z, np.load(root / "contacts.npz") as d:
        _, a = reconstruct(dict(z), dict(d), meta["robot"], False)
        np.testing.assert_allclose(
            a["object_world_N"], -z["pad_reaction_world_N"].sum(1), rtol=0, atol=1.0e-6
        )
        for key in ("time_s", "pad_index", "axes", "global_ids", "taxel_xyz_m"):
            a[key] = z[key]
    with (root / "object.npz").open("xb") as f:
        np.savez_compressed(f, **a)
