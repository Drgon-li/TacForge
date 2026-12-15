"""CAD surface sampling and finite-thickness elastic response."""

from time import perf_counter
import numpy as np
from matplotlib.tri import Triangulation
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from benchmark_v4.data.universa_geometry import volume_mesh


def stiffness(q, tet, E, nu):
    # Constant-strain linear tetrahedra, engineering shear strains.
    v = q[tet]
    grad = np.linalg.inv(np.concatenate([np.ones((*v.shape[:2], 1)), v], axis=2))[:, 1:, :].transpose(
        0, 2, 1
    )
    strain = np.zeros((len(tet), 6, 12))
    x, y, z = grad.transpose(2, 0, 1)
    strain[:, 0, 0::3] = x
    strain[:, 1, 1::3] = y
    strain[:, 2, 2::3] = z
    strain[:, 3, 0::3] = y
    strain[:, 3, 1::3] = x
    strain[:, 4, 1::3] = z
    strain[:, 4, 2::3] = y
    strain[:, 5, 0::3] = z
    strain[:, 5, 2::3] = x
    mu = E / (2 * (1 + nu))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    C = np.diag([2 * mu] * 3 + [mu] * 3)
    C[:3, :3] += lam
    vol = np.abs(np.linalg.det(v[:, 1:] - v[:, :1])) / 6
    k = (strain.transpose(0, 2, 1) @ C @ strain) * vol[:, None, None]
    dofs = (3 * tet[:, :, None] + np.arange(3)).reshape(-1, 12)
    K = coo_matrix(
        (k.ravel(), (np.repeat(dofs, 12, axis=1).ravel(), np.tile(dofs, (1, 12)).ravel())),
        shape=(3 * len(q),) * 2,
    ).tocsc()
    return K


def owners(xy):
    ij = np.floor((xy + [0.010, 0.0125]) / 0.0025).astype(int)
    return np.where((ij >= 0).all(1) & (ij < [8, 10]).all(1), ij[:, 1] * 8 + ij[:, 0], 80)


def surface_rule(order):
    n = int(np.sqrt(order))
    if n * n != order:
        raise ValueError(order)
    j, k = np.tril_indices(n)
    a = np.c_[k + 1 / 3, j - k + 1 / 3]
    j, k = np.tril_indices(n - 1)
    xy = np.r_[a, np.c_[k + 2 / 3, j - k + 2 / 3]] / n
    return np.c_[1 - xy.sum(1), xy], np.full(order, 1 / order)


class Pad:
    def __init__(self):
        g = volume_mesh(0.001, 3)
        self.q = g["points_m"] * [1, -1, -1]
        self.tri = g["top_triangles"]
        self.tet = g["tetrahedra"]
        self.fixed = np.zeros(len(self.q), bool)
        self.fixed[g["bottom_ids"]] = True
        self.find = Triangulation(*self.q[:, :2].T, triangles=self.tri).get_trifinder()
        xy = self.q[self.tri, :2]
        self.inv = np.linalg.inv((xy[:, 1:] - xy[:, :1]).transpose(0, 2, 1))

    def sample(self, xy):
        ix = self.find(*xy.T)
        ok = ix >= 0
        i = self.tri[ix]
        s = np.einsum("aij,aj->ai", self.inv[ix], xy - self.q[i[:, 0], :2])
        w = np.c_[1 - s.sum(1), s]
        w[~ok] = 0
        h = (w * self.q[i, 2]).sum(1)
        return i, w, h, ok


class Influence:
    """Precompute the dual of the 80 displacement and 81 backing-force readouts."""

    def __init__(self, spacing, layers):
        start = perf_counter()
        mesh = volume_mesh(spacing, layers)
        q = mesh["points_m"]
        top, bottom = mesh["top_ids"], mesh["bottom_ids"]
        xy = q[top, :2]
        self.xy = xy
        self.faces = mesh["top_triangles"] - top[0]
        self.find = Triangulation(*xy.T, triangles=self.faces).get_trifinder()
        triangles = xy[self.faces]
        self.inverse = np.linalg.inv((triangles[:, 1:] - triangles[:, :1]).transpose(0, 2, 1))
        region = np.zeros((len(top), 81))
        bary, weights = surface_rule(100)
        for b, w in zip(bary, weights):
            taxel = owners(np.einsum("j,ijk->ik", b, triangles))
            for j in range(3):
                np.add.at(region, (self.faces[:, j], taxel), mesh["top_projected_area_m2"] * w * b[j])
        avg = region[:, :80] / region[:, :80].sum(0)
        self.uniform = avg
        back = region / region.sum(1, keepdims=True)
        K = stiffness(q, mesh["tetrahedra"], 1e6, 0.45)
        free = np.arange(3 * len(bottom), K.shape[0])
        assert np.array_equal(bottom, np.arange(len(bottom)))
        self.surface = (top[:, None] * 3 + np.arange(3) - 3 * len(bottom)).ravel()
        self.solver = splu(K[free][:, free], permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0)
        self.reaction = K[: 3 * len(bottom), :][:, free]
        self.back = back
        self.avg = avg
        # Solve K_ff X = R.T. For surface loads f, R K_ff^-1 f = X.T f.
        self.kernel = np.empty((len(self.surface), 483))
        for first in range(0, 483, 12):
            cols = np.arange(first, min(first + 12, 483))
            rhs = np.zeros((len(free), len(cols)))
            for j, c in enumerate(cols):
                if c < 243:
                    rhs[:, j] = -(self.reaction[c % 3 :: 3].T @ back[:, c // 3])
                else:
                    rhs[self.surface[c % 3 :: 3], j] = avg[:, (c - 243) // 3]
            self.kernel[:, cols] = self.solver.solve(rhs)[self.surface]
        np.testing.assert_allclose(
            self.kernel[:, :243].reshape(-1, 81, 3).sum(1), np.tile(np.eye(3), (len(top), 1)), atol=2e-8
        )
        self.setup = perf_counter() - start
