"""Reference-material area average of a piecewise-linear triangular field.

Voronoi cells clipped to a declared pad footprint are a geometric candidate,
not measured electrode areas. This module does not infer force from displacement.
"""
import numpy as np
from scipy.sparse import csr_matrix

def surface_normal_displacement(points_world_m, world_from_surface):
    """Compression relative to a moving nominal TOP plane (local n=0)."""
    q = np.asarray(points_world_m, float)
    T = np.asarray(world_from_surface, float)
    if q.ndim != 3 or q.shape[-1] != 3 or T.shape != (len(q), 3, 4):
        raise ValueError('expected points [T,N,3] and top-plane frames [T,3,4]')
    if not np.allclose(np.einsum('tji,tjk->tik', T[:, :, :3], T[:, :, :3]), np.eye(3), atol=1e-06):
        raise ValueError('surface frame must be rigid')
    return -np.einsum('tni,ti->tn', q - T[:, None, :, 3], T[:, :, 2])

def clip(poly, normal, bound):
    """Clip xy plus optional linearly interpolated attributes by one half-plane."""
    if len(poly) == 0:
        return poly
    out = []
    prev = poly[-1]
    dp = prev[:2] @ normal - bound
    for cur in poly:
        dc = cur[:2] @ normal - bound
        if (dp <= 1e-14) != (dc <= 1e-14):
            t = dp / (dp - dc)
            out.append(prev + t * (cur - prev))
        if dc <= 1e-14:
            out.append(cur)
        prev, dp = (cur, dc)
    return np.asarray(out).reshape(-1, poly.shape[1])

def material_area_operator(vertices_uv_m, triangles, taxel_uv_m, bounds_m):
    """Return integral weights [taxel, vertex] in m² and covered area in m².

    Integrates the source FE shape functions over cell/triangle intersections.
    Uses reference/material area, not deformed surface area. The caller must
    supply normal displacement after removing host rigid motion.
    """
    uv = np.asarray(vertices_uv_m, float)
    tri = np.asarray(triangles)
    centers = np.asarray(taxel_uv_m, float)
    bounds = np.asarray(bounds_m, float)
    if uv.ndim != 2 or uv.shape[1] != 2 or centers.ndim != 2 or (centers.shape[1] != 2):
        raise ValueError('UV coordinates must be [N,2]')
    if tri.ndim != 2 or tri.shape[1] != 3 or tri.dtype.kind not in 'iu' or (tri.min() < 0) or (tri.max() >= len(uv)):
        raise ValueError('triangles must index source vertices')
    if bounds.shape != (2, 2) or not np.all(bounds[1] > bounds[0]) or (not np.isfinite(uv).all()) or (not np.isfinite(centers).all()):
        raise ValueError('invalid coordinates or footprint bounds')
    if len(np.unique(centers, axis=0)) != len(centers):
        raise ValueError('duplicate taxel centers')
    lo, hi = bounds
    base = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    matrix = np.zeros((len(centers), len(uv)))
    source = uv[tri]
    mins = source.min(1)
    maxs = source.max(1)
    for i, c in enumerate(centers):
        cell = base.copy()
        planes = []
        for j, d in enumerate(centers):
            if i == j:
                continue
            n = d - c
            n = n / np.linalg.norm(n)
            b = (d + c) @ n / 2
            cell = clip(cell, n, b)
            planes.append((n, b))
            if len(cell) < 3:
                break
        if len(cell) < 3:
            continue
        planes = [(np.array([1.0, 0]), hi[0]), (np.array([-1.0, 0]), -lo[0]), (np.array([0.0, 1]), hi[1]), (np.array([0.0, -1]), -lo[1])] + planes
        ids = np.flatnonzero(np.all(maxs >= cell.min(0) - 1e-14, axis=1) & np.all(mins <= cell.max(0) + 1e-14, axis=1))
        for k in ids:
            poly = np.column_stack((source[k], np.eye(3)))
            for n, b in planes:
                poly = clip(poly, n, b)
                if len(poly) < 3:
                    break
            for j in range(1, len(poly) - 1):
                a, b, c0 = (poly[0], poly[j], poly[j + 1])
                d1 = b[:2] - a[:2]
                d2 = c0[:2] - a[:2]
                area = abs(d1[0] * d2[1] - d1[1] * d2[0]) / 2
                matrix[i, tri[k]] += area * (a[2:] + b[2:] + c0[2:]) / 3
    if np.min(matrix) < -1e-15:
        raise ValueError('negative shape-function integral')
    areas = matrix.sum(1)
    return (csr_matrix(matrix), areas)

def average_displacement(integral_m2, area_m2, displacement_m):
    values = np.asarray(displacement_m, float)
    if values.ndim != 2 or values.shape[1] != integral_m2.shape[1] or (not np.isfinite(values).all()):
        raise ValueError('displacement must be finite [time, source_vertex]')
    valid = np.asarray(area_m2) > 0
    result = np.full((len(values), len(area_m2)), np.nan)
    result[:, valid] = (integral_m2 @ values.T).T[:, valid] / area_m2[valid]
    return (result, valid)
