"""Build the moving-frame tetrahedral pad from the registered Universa80 silicone."""

import numpy as np
from .geometry import ROOT
from benchmark_v4.data.universa_geometry import volume_mesh
from .layer import stiffness


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    g = volume_mesh(0.001, 3)
    q = g["points_m"]
    tet = g["tetrahedra"]
    fixed = g["bottom_ids"]
    assert np.array_equal(fixed, np.arange(len(fixed)))
    K = stiffness(q, tet, 1e6, 0.45).tobsr(blocksize=(3, 3))
    mass = np.bincount(tet.ravel(), weights=np.repeat(g["volume_m3"] * 960 / 4, 4))
    # Each complete regular cell contains two linear triangles. Some corner
    # cells are partial. Store the real triangulation, including its diagonal.
    lookup = np.full((28 * 34, 2, 3), -1, dtype=np.int32)
    ij = np.rint(q[:, :2] * 1000 + [14, 17]).astype(int)
    np.testing.assert_allclose(q[:, :2] * 1000, ij - [14, 17], atol=1e-8)
    for tri in g["top_triangles"]:
        pts = ij[tri]
        a, b = pts.min(0)
        assert np.all(np.ptp(pts, axis=0) == 1)
        ix = a * 34 + b
        slot = int(lookup[ix, 0, 0] != -1)
        assert lookup[ix, slot, 0] == -1
        lookup[ix, slot] = tri
    assert (lookup.reshape(28, 34, 2, 3)[4:24, 4:30] >= 0).all()
    assert np.count_nonzero(lookup[:, :, 0] >= 0) == len(g["top_triangles"])
    assert (mass > 0).all() and (K - K.T).max() < 1.0e-8
    for direction in np.eye(3):
        assert np.max(abs(K @ np.tile(direction, len(q)))) < 1.0e-8
    from scipy.sparse import diags

    f = 3 * len(fixed)
    D = diags(np.repeat(mass, 3)[f:] ** (-0.5))
    H = D @ K.tocsr()[f:, f:] @ D
    dt_bound = 2.0 / np.sqrt(np.abs(H).sum(1).max())
    assert dt_bound > 3.0e-6
    np.savez_compressed(
        ROOT / "pad_tet.npz",
        q=q,
        tet=tet,
        lookup=lookup,
        mass=mass,
        cols=K.indices,
        ptr=K.indptr,
        blocks=K.data,
        nfixed=len(fixed),
        dt_bound=dt_bound,
    )
    print("pad nodes/tets", len(q), len(tet), "mass", mass.sum(), "linear stability bound", dt_bound)


if __name__ == "__main__":
    build()
