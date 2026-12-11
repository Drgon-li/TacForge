"""Conservative geometric readout; no dynamics, smoothing, or force inference.

Cells are declared convex sensitive polygons in reference material coordinates.
Voronoi footprints are a candidate until actual electrode polygons are supplied.
"""
import numpy as np
from scipy.sparse import csr_matrix

def clip(poly, normal, bound):
    """Strict half-plane clipping: no finite-width overlap at cell boundaries."""
    if not len(poly):
        return poly
    out = []
    prev = poly[-1]
    dp = prev[:2] @ normal - bound
    for cur in poly:
        dc = cur[:2] @ normal - bound
        if (dp <= 0) != (dc <= 0):
            out.append(prev + dp / (dp - dc) * (cur - prev))
        if dc <= 0:
            out.append(cur)
        prev, dp = (cur, dc)
    return np.asarray(out).reshape(-1, poly.shape[1])

def polygon_area(p):
    p = np.asarray(p, float)
    if len(p):
        p = p - p[0]
    return abs(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1))) * 0.5 if len(p) > 2 else 0.0

def sensitive_regions(centers, bounds):
    centers = np.asarray(centers, float)
    bounds = np.asarray(bounds, float)
    if centers.ndim != 2 or centers.shape[1] != 2 or (not np.isfinite(centers).all()) or (len(np.unique(centers, axis=0)) != len(centers)):
        raise ValueError('finite unique [N,2] centers required')
    if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
        raise ValueError('invalid bounds')
    lo, hi = bounds
    rect = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    cells = []
    for i, c in enumerate(centers):
        p = rect.copy()
        for j, d in enumerate(centers):
            if i == j:
                continue
            n = (d - c) / np.linalg.norm(d - c)
            p = clip(p, n, (c + d) @ n / 2)
        cells.append(p)
    return cells

def _planes(cell):
    p = np.asarray(cell, float)
    if p.ndim != 2 or p.shape[1] != 2 or (not np.isfinite(p).all()) or (polygon_area(p) <= 0):
        raise ValueError('nonempty finite convex polygon required')
    signed = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1))
    if signed < 0:
        p = p[::-1]
    edges = np.roll(p, -1, axis=0) - p
    if np.any(np.linalg.norm(edges, axis=1) < 1e-16):
        p = p[np.linalg.norm(edges, axis=1) > 1e-16]
        edges = np.roll(p, -1, axis=0) - p
    n = np.column_stack([edges[:, 1], -edges[:, 0]])
    n /= np.linalg.norm(n, axis=1)[:, None]
    b = np.sum(p * n, axis=1)
    if np.max(p @ n.T - b) > 1e-12:
        raise ValueError('region must be convex')
    return (p, n, b)

def overlap_operator(triangles_uv_m, cells):
    """Sparse [cell,triangle] projected overlap area in m²; no renormalization.

    Supports incomplete/gapped sensitive regions. Overlapping regions are rejected
    if they double count a supplied triangle. Geometry outside cells stays outside.
    """
    tri = np.asarray(triangles_uv_m, float)
    if tri.ndim != 3 or tri.shape[1:] != (3, 2) or (not np.isfinite(tri).all()):
        raise ValueError('finite triangles [N,3,2] required')
    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    area = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) * 0.5
    if len(tri) == 0:
        return (csr_matrix((len(cells), 0)), area)
    lo = tri.min(1)
    hi = tri.max(1)
    rows = []
    cols = []
    data = []
    for i, cell in enumerate(cells):
        cell, n, b = _planes(cell)
        ids = np.flatnonzero(np.all(hi >= cell.min(0), axis=1) & np.all(lo <= cell.max(0), axis=1) & (area > 1e-24))
        if not len(ids):
            continue
        inside = np.all(tri[ids] @ n.T <= b, axis=(1, 2))
        rows.extend([i] * int(inside.sum()))
        cols.extend(ids[inside])
        data.extend(area[ids[inside]])
        for j in ids[~inside]:
            p = tri[j]
            for nn, bb in zip(n, b):
                p = clip(p, nn, bb)
                if len(p) < 3:
                    break
            a = polygon_area(p)
            if a > 1e-24:
                rows.append(i)
                cols.append(j)
                data.append(a)
    W = csr_matrix((data, (rows, cols)), shape=(len(cells), len(tri)))
    covered = np.asarray(W.sum(0)).ravel()
    if np.any(covered > area + np.maximum(1e-18, area * 1e-08)):
        raise ValueError(('overlapping regions double count area', float(np.max(covered - area)), float(area[np.argmax(covered - area)])))
    return (W, area)

def integrated_load_readout(overlap_m2, triangle_area_m2, triangle_load_N):
    """Distribute already-integrated triangle loads by overlap FRACTION, not area."""
    a = np.asarray(triangle_area_m2, float)
    f = np.asarray(triangle_load_N, float)
    if f.shape[-1] != len(a) or not np.isfinite(f).all():
        raise ValueError('invalid load')
    if np.any((a <= 1e-24) & (np.abs(f).max(axis=tuple(range(f.ndim - 1))) > 1e-15)):
        raise ValueError('nonzero load on degenerate triangle')
    density = np.divide(f, a, out=np.zeros_like(f), where=a > 1e-24)
    result = np.asarray(overlap_m2 @ density.reshape(-1, len(a)).T).T.reshape(*f.shape[:-1], overlap_m2.shape[0])
    return (result, f.sum(-1) - result.sum(-1))

def pressure_readout(triangles_local_m, pressure_pa, cells):
    """Constant normal traction magnitude -> pad-normal compression magnitude.

    p*dA*abs(n_surface dot n_pad) = p*dA_uv. Both sides of an interface must
    NOT be supplied twice. No signed vector reaction is claimed from unoriented
    pressure triangles. Returns uncovered projected load separately.
    """
    t = np.asarray(triangles_local_m, float)
    p = np.asarray(pressure_pa, float)
    if t.ndim != 3 or t.shape[1:] != (3, 3) or p.shape != (len(t),) or (not np.isfinite(p).all()):
        raise ValueError('invalid pressure triangles')
    W, A = overlap_operator(t[:, :, :2], cells)
    f = np.asarray(W @ p).ravel()
    return (f, float(p @ A - f.sum()), W, A)

def refined_triangles(level=2):
    cells = np.eye(3)[None]
    for _ in range(level):
        a, b, c = (cells[:, 0], cells[:, 1], cells[:, 2])
        ab, bc, ca = ((a + b) / 2, (b + c) / 2, (c + a) / 2)
        cells = np.stack([np.stack([a, ab, ca], 1), np.stack([ab, b, bc], 1), np.stack([ca, bc, c], 1), np.stack([ab, bc, ca], 1)], 1).reshape(-1, 3, 3)
    return cells

def fem_support(material, top_triangles, sample_uv, sample_area, sample_owner, rest):
    """Reconstruct frozen level-2 three-point quadrature, CHECK all native inputs.

    Each refined triangle gets the SUM of its three sample forces; its resulting
    piecewise constant pressure is a declared derived approximation, not an exact
    sub-quadrature traction field. This never invents a disk from centroid+area.
    """
    mat = np.asarray(material, float)
    tri = np.asarray(top_triangles, int)
    cells = refined_triangles()
    rule = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
    w = np.einsum('qi,cij->cqj', rule, cells).reshape(-1, 3).astype(np.float32)
    expected = np.einsum('sj,tjk->tsk', w, mat[tri])[:, :, :2].reshape(-1, 2)
    np.testing.assert_allclose(expected, sample_uv, rtol=0, atol=2e-10)
    xyz = np.asarray(rest)[tri]
    area = np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1) * 0.5
    np.testing.assert_allclose(np.repeat(area / 48, 48), sample_area, rtol=2e-06, atol=1e-16)
    owners = np.asarray(sample_owner).reshape(len(tri), 48)
    if not np.all(owners == owners[:, :1]):
        raise ValueError('mixed triangle owners')
    sub = np.einsum('sij,tjk->tsik', cells, mat[tri])[:, :, :, :2].reshape(-1, 3, 2)
    return (sub, np.repeat(owners[:, 0], 16))
