"""Finite-thickness linear FE compliance with an explicit support boundary."""
import time
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from benchmark_v4.observations.mesh_reference import geometry
from benchmark_v4.observations.material import Material

def build(grid=(17, 25, 7), material=Material(), mesh=None, bond_stiffness_N_m3=None):
    t0 = time.perf_counter()
    if bond_stiffness_N_m3 is not None:
        if mesh is None or not np.isfinite(bond_stiffness_N_m3) or bond_stiffness_N_m3 <= 0:
            raise ValueError('finite positive bond stiffness requires a CAD mesh with nodal areas')
    if mesh is None:
        x, tets, top, bottom, _, vol, _ = geometry(grid)
        if material.thickness_m != 0.0015:
            raise ValueError('legacy mesh thickness fixed at 1.5 mm')
    else:
        x, tets, top, vol = [mesh[k] for k in ('points_m', 'tetrahedra', 'top_triangles', 'volume_m3')]
        bottom = np.zeros(len(x), bool)
        bottom[mesh['bottom_ids']] = True
    mu = material.young_pa / (2 * (1 + material.poisson))
    lam = 2 * mu * material.poisson / (1 - 2 * material.poisson)
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[np.arange(3), np.arange(3)] += 2 * mu
    C[3:, 3:] = np.eye(3) * mu
    rows = []
    cols = []
    values = []
    for tet, V in zip(tets, vol):
        grad = np.linalg.inv(np.column_stack([np.ones(4), x[tet]]))[1:, :].T
        b = np.zeros((6, 12))
        for j, (gx, gy, gz) in enumerate(grad):
            b[:, 3 * j:3 * j + 3] = [[gx, 0, 0], [0, gy, 0], [0, 0, gz], [gy, gx, 0], [0, gz, gy], [gz, 0, gx]]
        k = b.T @ C @ b * V
        ids = (3 * tet[:, None] + np.arange(3)).ravel()
        rows.extend(np.repeat(ids, 12))
        cols.extend(np.tile(ids, 12))
        values.extend(k.ravel())
    K = coo_matrix((values, (rows, cols)), shape=(3 * len(x),) * 2).tocsc()
    if bond_stiffness_N_m3 is None:
        free = np.flatnonzero(~np.repeat(bottom, 3))
        support = 'fixed entire lower envelope'
    else:
        nodal_area = np.asarray(mesh['bottom_area_m2'])
        if nodal_area.shape != (len(mesh['bottom_ids']),) or not np.all(np.isfinite(nodal_area) & (nodal_area > 0)):
            raise ValueError('CAD support areas must be positive and match lower-envelope nodes')
        stiffness = np.zeros(len(x))
        stiffness[mesh['bottom_ids']] = bond_stiffness_N_m3 * nodal_area
        K = K + diags(np.repeat(stiffness, 3), format='csc')
        free = np.arange(3 * len(x))
        support = 'isotropic finite area bonds to fixed lower-envelope anchors'
    solver = splu(K[free][:, free])
    B = np.zeros((3 * len(x), len(top)))
    for j, face in enumerate(top):
        B[3 * face + 2, j] = -1 / 3
    bf = B[free]
    H = np.empty((len(top), len(top)))
    for begin in range(0, len(top), 32):
        H[:, begin:begin + 32] = bf.T @ solver.solve(bf[:, begin:begin + 32])
    area = np.linalg.norm(np.cross(x[top[:, 1]] - x[top[:, 0]], x[top[:, 2]] - x[top[:, 0]]), axis=1) / 2
    axes = [1, 0] if mesh is None else [0, 1]
    discretization = dict(grid=np.asarray(grid)) if mesh is None else dict(
        spacing_m=np.asarray(mesh['spacing_m']), layers=np.asarray(mesh['layers']))
    if bond_stiffness_N_m3 is not None:
        discretization['bond_stiffness_N_m3'] = np.asarray(bond_stiffness_N_m3)
    return dict(H_m_per_N=H, triangle_uv_m=x[top][:, :, axes], uv_m=x[top].mean(1)[:, axes],
                area_m2=area, precompute_s=np.asarray(time.perf_counter() - t0), **discretization,
                young_modulus_Pa=np.asarray(material.young_pa), poisson_ratio=np.asarray(material.poisson),
                thickness_m=np.asarray(material.thickness_m), thickness_reference=np.asarray(
                    'uniform geometry' if mesh is None else 'material reference; actual local thickness from CAD mesh'),
                operator_semantics=np.asarray(f'm/N; vertical uniform traction per finite triangle; {support}; linear quasistatic'),
                support_mode=np.asarray(support), points_m=x, top_triangles=top, tetrahedra=tets, bottom_mask=bottom)

def load_assignment(points_uv, triangles):
    """Geometry-only precomputation, independent of loads and scene."""
    from scipy.spatial import cKDTree
    centres = triangles.mean(1)
    tree = cKDTree(centres)
    _, ids = tree.query(points_uv, k=min(12, len(triangles)))
    ids = np.asarray(ids).reshape(len(points_uv), -1)
    chosen = np.full(len(points_uv), -1)
    for rank in range(ids.shape[1]):
        idx = ids[:, rank]
        tri = triangles[idx]
        uv = np.linalg.solve(np.stack([tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]], axis=2), (points_uv - tri[:, 0])[..., None])[..., 0]
        inside = (uv.min(1) >= -1e-09) & (uv.sum(1) <= 1 + 1e-09) & (chosen < 0)
        chosen[inside] = idx[inside]
    if (chosen < 0).any():
        raise ValueError('quadrature outside influence surface')
    return chosen

def distribute(points_uv, forces, triangles):
    """Assign quadrature forces to finite patches without loss."""
    return np.bincount(load_assignment(points_uv, triangles), weights=forces, minlength=len(triangles))
