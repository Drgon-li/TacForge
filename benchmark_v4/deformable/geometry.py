"""Shared workcell. Only the bench specimen has bonded nodes."""

from pathlib import Path
import numpy as np
from itertools import permutations
from benchmark_v4.data.universa_geometry import sensor_definition, mesh_triangles


def volume_ratio_numerator(q, tet):
    return np.linalg.det(q[tet[:, 1:]] - q[tet[:, :1]])


def surface_faces(tets):
    faces = np.concatenate([tets[:, list(ids)] for ids in ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3))])
    _, ids, count = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    return faces[ids[count == 1]]


FIXTURES = Path(__file__).resolve().parent / "assets"
ROOT = Path(__file__).resolve().parents[1] / "outputs" / "deformable" / "pad"
SHAPES = ["foam", "rubber_duck_toy"]


def block(bench):
    nx, ny, nz = (9, 10, 10) if bench else (12, 12, 16)
    q = np.stack(
        np.meshgrid(
            np.linspace(-nx, nx, nx + 1),
            np.linspace(-ny, ny, ny + 1),
            np.linspace(0, 2 * nz, nz + 1),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    # Round edges by projecting a regular grid onto a filleted box.
    r = q - [0, 0, nz]
    c = np.clip(r, -np.array([nx, ny, nz]) + 3, np.array([nx, ny, nz]) - 3)
    d = r - c
    q = (
        c
        + d * np.minimum(1, 3 / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1.0e-6))
        + [0, 0, nz]
    )
    if bench:
        q[:: nz + 1, 2] = 0.0  # Bond the entire bottom layer of the specimen.
    grid = np.arange(len(q)).reshape(nx + 1, ny + 1, nz + 1)
    tet = []
    for order in permutations(range(3)):
        step = np.vstack((np.zeros(3, int), np.cumsum(np.eye(3, dtype=int)[list(order)], axis=0)))
        tet.append(
            np.stack([grid[i : i + nx, j : j + ny, k : k + nz] for i, j, k in step], -1).reshape(-1, 4)
        )
    t = np.concatenate(tet)
    flip = np.linalg.det(q[t[:, 1:]] - q[t[:, :1]]) < 0
    t[flip] = t[flip][:, [0, 2, 1, 3]]
    return q * 0.001, t


def body(shape, bench):
    if shape == "foam":
        q, t = block(bench)
    else:
        dat = np.load(FIXTURES / (shape + ".npz"))
        q = dat["points"].astype(float)
        t = dat["tet"]
        if shape == "rubber_duck_toy":
            q = q[:, [1, 0, 2]] * [-1, 1, 1]
    vol = np.linalg.det(q[t[:, 1:]] - q[t[:, :1]]) / 6
    assert min(vol) > 0
    com = np.average(q[t].mean(axis=1), axis=0, weights=vol)
    q -= np.r_[com[:2], q[:, 2].min()]
    fixed = (q[:, 2] < 1e-8) if bench else np.zeros(len(q), bool)
    return q, t.astype("i"), fixed


def quadrature(q, t, pitch):
    tri = surface_faces(t)
    v = q[tri]
    sizes = np.maximum(
        1, np.ceil(np.linalg.norm(v - np.roll(v, 1, axis=1), axis=2).max(1) / pitch).astype(int)
    )
    ids = []
    b = []
    weight = []
    for n in np.unique(sizes):
        s = tri[sizes == n]
        j, k = np.tril_indices(n)
        j2, k2 = np.tril_indices(n - 1)
        uv = np.r_[np.c_[k + 1 / 3, j - k + 1 / 3], np.c_[k2 + 2 / 3, j2 - k2 + 2 / 3]] / n
        ids.append(np.repeat(s, n * n, axis=0))
        b.append(np.tile(np.c_[1 - uv.sum(1), uv], (len(s), 1)))
        weight.append(np.full(len(s) * n * n, 1 / (n * n)))
    return np.concatenate(ids), np.concatenate(b), np.concatenate(weight)


def cad():
    ROOT.mkdir(parents=True, exist_ok=True)
    import open3d as o3d

    xyz, ix = np.unique(
        mesh_triangles(sensor_definition(), "silicone").reshape(-1, 3), axis=0, return_inverse=True
    )
    query = o3d.t.geometry.RaycastingScene(nthreads=5)
    query.add_triangles(
        o3d.core.Tensor(xyz.astype("f")), o3d.core.Tensor(ix.reshape(-1, 3).astype("uint32"))
    )
    lo = np.array([-0.0144, -0.0174, -0.0033])
    step = 0.000075
    x, y, z = [np.arange(l, h + step / 2, step) for l, h in zip(lo, [0.0144, 0.0174, 0.0003])]
    pts = np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1)
    phi = np.empty(pts.shape[:-1], "f")
    for i in range(0, len(phi), 20):
        phi[i : i + 20] = query.compute_signed_distance(
            o3d.core.Tensor(pts[i : i + 20].astype("f")), nthreads=5, nsamples=3
        ).numpy()
    xy = pts[:, :, 0, :2]
    rays = np.zeros((*xy.shape[:2], 6), "f")
    rays[:, :, :2] = xy
    rays[:, :, 2] = 0.001
    rays[:, :, 5] = -1
    height = 0.001 - query.cast_rays(o3d.core.Tensor(rays), nthreads=5)["t_hit"].numpy()
    height[~np.isfinite(height)] = -0.003
    height = np.minimum(height, 0.0)
    field = np.stack([phi, *np.gradient(phi, step, axis=(0, 1, 2))], axis=3)
    np.savez_compressed(ROOT / "pad.npz", field=field, lo=lo, height=height, step=step)


def cavity(q, t):
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import coo_matrix

    f = surface_faces(t)
    graph = coo_matrix((np.ones(f.size), (f.ravel(), np.roll(f, 1, 1).ravel())), shape=(len(q),) * 2)
    _, g = connected_components(graph)
    shells = [f[g[f[:, 0]] == i] for i in np.unique(g[f[:, 0]])]
    inner = [s for s in shells if np.linalg.det(q[s]).sum() < 0]
    assert len(inner) == 1
    return inner[0], -np.linalg.det(q.astype(float)[inner[0]]).sum() / 6


def columns():
    """Pressure columns on the same CAD-envelope discretization as the V4.2 full reference."""
    from .layer import Pad

    p = Pad()
    a = np.load(ROOT / "pad.npz")
    q = np.moveaxis(np.indices(a["height"].shape), 0, -1) * float(a["step"]) + a["lo"][:2]
    h, valid = p.sample(q.reshape(-1, 2) * [1.0, -1.0])[2:]
    np.save(ROOT / "columns.npy", np.where(valid, -h, -0.003).reshape(q.shape[:2]).astype("f"))


if __name__ == "__main__":
    cad()
    columns()
