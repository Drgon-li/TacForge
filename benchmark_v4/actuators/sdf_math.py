"""Pure geometric & contact-cone math for online CAD-SDF tactile readout.

Includes:
- Second-order Coulomb friction-cone projection and dual-FISTA resultant allocation (fit_cones)
- ADMM wrench-constrained cone inference (infer_wrench)
- Exact triangle-vs-box polygon clipping for grazing contacts (clipped_box_patch)
- Hierarchical front-facet refinement for grazing cylinder edges (refine_cylinder_edge)
- CAD surface quadrature, front-surface height rasterization, and BoxSensor
"""

from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import Delaunay, cKDTree

try:
    from numba import njit as _njit
except ImportError:  # pragma: no cover - optional acceleration for offline environments
    def _njit(*_args, **_kwargs):
        def _wrap(fn):
            return fn
        return _wrap


@_njit(cache=True)
def fit_cones(weights: np.ndarray, normals: np.ndarray, target: np.ndarray, mu: float) -> np.ndarray:
    """Weighted least-squares projection onto per-cell Coulomb cones matching a fixed resultant."""
    n = len(weights)
    out = np.zeros((n, 3))
    total = weights.sum()
    if total == 0.0:
        return out
    v = target.copy()
    last = v.copy()
    momentum = 1.0
    for _ in range(600):
        residual = target.copy()
        for i in range(n):
            if weights[i] <= 0.0:
                continue
            axis = normals[i]
            a = v[0] * axis[0] + v[1] * axis[1] + v[2] * axis[2]
            x = v[0] - a * axis[0]
            y = v[1] - a * axis[1]
            z = v[2] - a * axis[2]
            s = (x * x + y * y + z * z) ** 0.5
            w = weights[i] / total
            if s <= mu * a:
                for j in range(3):
                    out[i, j] = w * v[j]
            else:
                h = max(0.0, (a + mu * s) / (1.0 + mu * mu))
                k = mu * h / max(s, 1e-30)
                out[i, 0] = w * (h * axis[0] + k * x)
                out[i, 1] = w * (h * axis[1] + k * y)
                out[i, 2] = w * (h * axis[2] + k * z)
            for j in range(3):
                residual[j] -= out[i, j]
        if np.max(np.abs(residual)) < 1e-8:
            break
        next_v = v + residual
        next_m = (1.0 + np.sqrt(1.0 + 4.0 * momentum * momentum)) * 0.5
        v = next_v + (momentum - 1.0) / next_m * (next_v - last)
        last = next_v
        momentum = next_m
    return out


def project_coulomb_cones(force: np.ndarray, normal: np.ndarray, mu: float) -> np.ndarray:
    """Euclidean projection of per-cell 3D forces onto oriented Coulomb cones."""
    axial = np.sum(force * normal, axis=1)
    tangent = force - axial[:, None] * normal
    size = np.linalg.norm(tangent, axis=1)
    projected = np.maximum(0.0, (axial + mu * size) / (1.0 + mu * mu))
    scale = np.divide(mu * projected, size, out=np.zeros_like(size), where=size > 0.0)
    return np.where(
        (size <= mu * axial)[:, None],
        force,
        projected[:, None] * normal + scale[:, None] * tangent,
    )


def infer_wrench(
    prior: np.ndarray,
    normals: np.ndarray,
    arms_m: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray,
    mu: float = 0.5,
    arm_scale: float = 0.006,
    regularization: float = 0.01,
) -> tuple[np.ndarray, bool, int]:
    """ADMM per-cell 3D force allocation subject to oriented Coulomb cones and target wrench."""
    if np.any(weights <= 0.0) or len(weights) == 0 or mu <= 0.0 or regularization <= 0.0 or arm_scale <= 0.0:
        raise ValueError("Expected positive support, friction, and scales")
    root = np.sqrt(weights / weights.sum())
    matrix = np.zeros((4, len(root), 3), dtype=np.float64)
    matrix[:3] = np.eye(3)[:, None, :]
    matrix[3, :, 0] = -arms_m[:, 1] / arm_scale
    matrix[3, :, 1] = arms_m[:, 0] / arm_scale
    matrix = (matrix * root[None, :, None]).reshape(4, -1)
    if target[2] > 0.0:
        raise ValueError("Expected a compressive axial boundary")
    if target[2] == 0.0:
        if np.any(-normals[:, 2] <= mu * np.linalg.norm(normals[:, :2], axis=1)):
            raise ValueError("Zero axial force is ambiguous for a side-facing patch")
        return np.zeros_like(prior), True, 0
    axial = matrix[2]
    B = matrix[[0, 1, 3]]
    rhs = np.r_[target[:2], target[3] / arm_scale]
    rho = 0.1
    diagonal = rho + regularization
    small = np.linalg.solve(diagonal * np.eye(3) + B @ B.T, B)

    def inverse(vec: np.ndarray) -> np.ndarray:
        return (vec - B.T @ (small @ vec)) / diagonal

    u = inverse(axial)
    axial_step = u / (axial @ u)
    ref = prior / root[:, None]
    constant = B.T @ rhs + regularization * ref.ravel()
    z = project_coulomb_cones(ref, normals, mu).ravel()
    dual = np.zeros_like(z)
    for k in range(1500):
        x = inverse(constant + rho * (z - dual))
        x -= axial_step * (axial @ x - target[2])
        prev = z
        z = project_coulomb_cones((x + dual).reshape(-1, 3), normals, mu).ravel()
        dual += x - z
        if (
            np.max(np.abs(x - z)) < 1e-8
            and rho * np.max(np.abs(z - prev)) < 1e-8
            and abs(axial @ z - target[2]) < 1e-8
        ):
            return z.reshape(-1, 3) * root[:, None], True, k + 1
    return z.reshape(-1, 3) * root[:, None], False, k + 1


def load_obj_triangles(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Wavefront OBJ triangle loader (no external mesh dependency)."""
    nodes: list[list[float]] = []
    faces: list[list[int]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("v "):
            nodes.append(list(map(float, line.split()[1:4])))
        elif line.startswith("f "):
            idx = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
            faces.extend([[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)])
    return np.asarray(nodes, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def front_mesh_from_obj(path: Path, xyz: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, cKDTree]:
    verts, faces = load_obj_triangles(path)
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ctr = tri.mean(axis=1)
    n *= np.sign(((ctr - verts.mean(0)) * n).sum(1))[:, None]
    tree = cKDTree(xyz)
    use = (n * normals[tree.query(ctr)[1]]).sum(1) > 0.25 * np.linalg.norm(n, axis=1)
    return tri[use], tree


def clipped_box_patch(
    tri: np.ndarray,
    tree: cKDTree,
    center: np.ndarray,
    rotation: np.ndarray,
    half: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Clip front CAD triangles against an oriented box to resolve grazing contacts."""
    obj = (tri - center) @ rotation
    keep = ((obj.min(1) < half) & (obj.max(1) > -half)).all(1)
    weights = np.zeros((tree.n, 6), dtype=np.float64)
    area = np.zeros_like(weights)
    for polygon in obj[keep]:
        for axis in range(3):
            for sign in (-1, 1):
                d = half[axis] - sign * polygon[:, axis]
                if not (d > 0).any():
                    polygon = np.empty((0, 3), dtype=np.float64)
                    break
                if (d >= 0).all():
                    continue
                vertices = []
                for j, v in enumerate(polygon):
                    if (d[j] > 0) != (d[j - 1] > 0):
                        vertices.append(polygon[j - 1] + (v - polygon[j - 1]) * d[j - 1] / (d[j - 1] - d[j]))
                    if d[j] > 0:
                        vertices.append(v)
                polygon = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
            if len(polygon) < 3:
                break
        for j in range(1, len(polygon) - 1):
            t = polygon[[0, j, j + 1]]
            c = t.mean(0)
            a = float(0.5 * np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])))
            d = half - np.abs(c)
            axis = int(d.argmin())
            if d[axis] <= 0.0:
                continue
            taxel = int(tree.query(c @ rotation.T + center)[1])
            face = 2 * axis + int(c[axis] > 0.0)
            weights[taxel, face] += a * d[axis]
            area[taxel, face] += a
    return weights, area


def refine_cylinder_edge(
    region,
    A: np.ndarray,
    offset: np.ndarray,
    radius: float,
    half: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Hierarchically subdivide front CAD facets intersecting a grazing cylinder."""
    w = np.zeros(len(region.channels), dtype=np.float64)
    area = np.zeros_like(w)
    if not hasattr(region, "front"):
        return w, area
    tri = region.front @ A + offset
    for _ in range(13):
        if not len(tri):
            break
        lo = tri.min(1)
        hi = tri.max(1)
        dist = np.maximum(0.0, np.maximum(lo[:, :2], -hi[:, :2]))
        tri = tri[(np.square(dist).sum(1) < radius**2) & (lo[:, 2] < half) & (hi[:, 2] > -half)]
        if not len(tri):
            break
        c = tri.mean(1)
        v = np.stack([c, (tri[:, 0] + c) / 2, (tri[:, 1] + c) / 2, (tri[:, 2] + c) / 2], 1)
        depth = np.minimum(radius - np.linalg.norm(v[:, :, :2], axis=2), half - np.abs(v[:, :, 2]))
        if (depth > 0).any():
            aa = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) * 0.5
            i, j = np.where(depth > 0)
            ch = region.tree.query((v[i, j] - offset) @ A.T)[1]
            np.add.at(w, ch, aa[i] * 0.25 * depth[i, j])
            np.add.at(area, ch, aa[i] * 0.25)
            return w, area
        a, b, c = tri.transpose(1, 0, 2)
        ab = (a + b) / 2
        bc = (b + c) / 2
        ca = (c + a) / 2
        tri = np.concatenate([np.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    return w, area


def surface_quadrature(tris: np.ndarray, spacing: float = 0.00025) -> tuple[np.ndarray, np.ndarray]:
    points = []
    areas = []
    for tri in tris:
        a, b, c = tri
        area = float(np.linalg.norm(np.cross(b - a, c - a)) * 0.5)
        if area < 1e-14:
            continue
        n = max(1, int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c)) / spacing)))
        j, k = np.tril_indices(n)
        l = j - k
        uv = [np.c_[k + 1 / 3, l + 1 / 3]]
        if n > 1:
            j, k = np.tril_indices(n - 1)
            uv.append(np.c_[k + 2 / 3, j - k + 2 / 3])
        uv_arr = np.concatenate(uv) / n
        points.append(a + uv_arr[:, 0, None] * (b - a) + uv_arr[:, 1, None] * (c - a))
        areas.append(np.full(len(uv_arr), area / n**2))
    return np.concatenate(points), np.concatenate(areas)


def surface_grid(tris: np.ndarray, spacing: float) -> np.ndarray:
    """Rasterize the upper (+Z) front skin of a triangle mesh onto a regular XY grid."""
    lo = tris.min(axis=(0, 1))
    hi = tris.max(axis=(0, 1))
    x = np.arange(lo[0] + spacing / 2, hi[0], spacing)
    y = np.arange(lo[1] + spacing / 2, hi[1], spacing)
    z = np.full((len(y), len(x)), -np.inf)
    for tri in tris:
        a, b, c = tri
        dx = b - a
        dy = c - a
        det = dx[0] * dy[1] - dx[1] * dy[0]
        if abs(det) < 1e-18:
            continue
        i, j = np.searchsorted(x, [min(tri[:, 0]), max(tri[:, 0])], side="left")
        k, l = np.searchsorted(y, [min(tri[:, 1]), max(tri[:, 1])], side="left")
        if i == j or k == l:
            continue
        xx = x[None, i:j] - a[0]
        yy = y[k:l, None] - a[1]
        r = (xx * dy[1] - yy * dy[0]) / det
        s = (dx[0] * yy - dx[1] * xx) / det
        inside = (r >= 0) & (s >= 0) & (r + s <= 1)
        heights = np.where(inside, a[2] + dx[2] * r + dy[2] * s, -np.inf)
        np.maximum(z[k:l, i:j], heights, out=z[k:l, i:j])
    v, u = np.where(np.isfinite(z))
    return np.column_stack((x[u], y[v], z[v, u]))


def pad_quadrature_layouts(asset: str, asset_folder: Path) -> list[tuple]:
    """Compute CAD surface quadrature points and taxel ownership for an actuator asset."""
    if asset == "tesollo_dex01":
        z = np.load(asset_folder / "dex01_layout_740.npz")
        xyz = z["local_pos_m"]
        pixels = z["taxel2pixel"]
        lookup = {tuple(map(int, uv)): j for j, uv in enumerate(pixels)}
        faces = []
        for (u, v), _ in lookup.items():
            square = [lookup.get(k) for k in ((u, v), (u + 1, v), (u + 1, v + 1), (u, v + 1))]
            found = [j for j in square if j is not None]
            if len(found) == 4:
                faces.extend([[found[0], found[1], found[2]], [found[0], found[2], found[3]]])
            elif len(found) == 3:
                faces.append(found)
        tri = xyz[np.array(faces)]
        pitch = float(np.median(cKDTree(xyz).query(xyz, k=2)[0][:, 1]))
        tri = tri[np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(1) < 3 * pitch]
        pts, surf_area = surface_quadrature(tri)
        ids = cKDTree(xyz).query(pts)[1]
        return [(f"rl_dg_{k + 1}_sensor", pts, surf_area, ids, xyz) for k in range(5)]
    if asset == "leap_uskin":
        z = np.load(asset_folder / "layout_motion.npz")
        out = []
        for k in range(18):
            channels = np.flatnonzero(z["pad_index"] == k)
            xyz = z["xyz"][channels]
            tri = Delaunay(z["taxel_uv_m"][channels]).simplices
            pts, surf_area = surface_quadrature(xyz[tri])
            ids = cKDTree(xyz).query(pts)[1]
            out.append((str(z["hosts"][channels[0]]), pts, surf_area, ids, xyz))
        return out
    if asset == "m3025":
        config = json.loads((asset_folder / "m3025.json").read_text(encoding="utf-8"))
        xyz = np.asarray(config["positions_m"], dtype=np.float64)
        verts, faces = load_obj_triangles(asset_folder / "mujoco/converted_meshes/collision_convex_hull.obj")
        tris = verts[faces]
        normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        ctr = tris.mean(1)
        outward = np.sign(np.sum(normal * (ctr - verts.mean(axis=0)), axis=1))
        normal *= outward[:, None]
        tree = cKDTree(xyz)
        _, near = tree.query(ctr)
        outward_taxel = np.asarray(config["outward_normals_sensor"], dtype=np.float64)[near]
        mask = (normal * outward_taxel).sum(1) > 0.25 * np.linalg.norm(normal, axis=1)
        pts, area = surface_quadrature(tris[mask])
        ids = tree.query(pts)[1]
        return [(f"{side}_m3025", pts, area, ids, xyz) for side in ("left", "right")]
    root = ET.parse(asset_folder / "xhand_right.xml")
    out = []
    for b in root.iter("body"):
        sites = b.findall("site")
        if len(sites) != 120:
            continue
        xyz = np.asarray([np.fromstring(site.get("pos"), sep=" ") for site in sites])
        ii = np.arange(len(sites)).reshape(10, 12)
        a = ii[:-1, :-1].ravel()
        d = ii[1:, 1:].ravel()
        tris = np.concatenate([np.c_[a, ii[:-1, 1:].ravel(), d], np.c_[a, d, ii[1:, :-1].ravel()]])
        pts, area = surface_quadrature(xyz[tris])
        ids = cKDTree(xyz).query(pts)[1]
        out.append((b.get("name"), pts, area, ids, xyz))
    return out


@_njit(cache=True)
def integrate_box_sdf(
    points: np.ndarray,
    area: np.ndarray,
    mean: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    starts: np.ndarray,
    owners: np.ndarray,
    total: np.ndarray,
    matrix: np.ndarray,
    offset: np.ndarray,
    half: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the negative interior SDF of an axis-aligned box over binned pad quadrature cells."""
    weights = np.zeros((77, 6))
    surface = np.zeros((77, 6))
    min_dist = np.empty(6)
    max_dist = np.empty(6)
    center_dist = np.empty(6)
    for k in range(len(mean)):
        outside = False
        for j in range(3):
            mid = offset[j]
            radius = 0.0
            value = offset[j]
            for i in range(3):
                mid += centers[k, i] * matrix[i, j]
                radius += radii[k, i] * abs(matrix[i, j])
                value += mean[k, i] * matrix[i, j]
            if abs(mid) - radius >= half[j]:
                outside = True
                break
            for side in range(2):
                sign = 2 * side - 1
                face = 2 * j + side
                min_dist[face] = half[j] - sign * mid - radius
                max_dist[face] = half[j] - sign * mid + radius
                center_dist[face] = half[j] - sign * value
        if outside:
            continue
        face = int(center_dist.argmin())
        uniform = min_dist[face] >= 0.0
        for other in range(6):
            if other != face and min_dist[other] < max_dist[face]:
                uniform = False
        if uniform:
            weights[owners[k], face] += total[k] * center_dist[face]
            surface[owners[k], face] += total[k]
            continue
        for ip in range(starts[k], starts[k + 1]):
            depth = 1.0e20
            winner = 0
            for j in range(3):
                value = (
                    offset[j]
                    + points[ip, 0] * matrix[0, j]
                    + points[ip, 1] * matrix[1, j]
                    + points[ip, 2] * matrix[2, j]
                )
                d = half[j] - abs(value)
                if d < depth:
                    depth = d
                    winner = 2 * j + int(value > 0.0)
            if depth > 0.0:
                weights[owners[k], winner] += depth * area[ip]
                surface[owners[k], winner] += area[ip]
    return weights, surface


class BoxSensor:
    """Finite-box online SDF integrator on the M3025 front skin."""

    def __init__(self, geom: dict, m3025_dir: Path):
        _, points, area, ids, xyz = pad_quadrature_layouts("m3025", m3025_dir)[0]
        self.xyz = xyz
        bins = np.floor((points - points.min(0)) / 0.0005).astype(np.int32)
        keys = np.ravel_multi_index((*bins.T, ids), (*tuple(bins.max(0) + 1), 77))
        order = np.argsort(keys, kind="stable")
        starts = np.r_[0, np.flatnonzero(np.diff(keys[order])) + 1]
        points = np.ascontiguousarray(points[order])
        area = area[order]
        total = np.add.reduceat(area, starts)
        low = np.minimum.reduceat(points, starts, axis=0)
        high = np.maximum.reduceat(points, starts, axis=0)
        self.cells = (
            points,
            area,
            np.add.reduceat(points * area[:, None], starts, axis=0) / total[:, None],
            (low + high) * 0.5,
            (high - low) * 0.5,
            np.r_[starts, len(area)],
            ids[order[starts]],
            total,
        )
        self.half = np.asarray(geom["half_size"], dtype=np.float64)
        self.center = np.asarray(geom["pos"], dtype=np.float64)
        self.faces = np.repeat(np.eye(3), 2, axis=0) * np.tile([-1.0, 1.0], 3)[:, None]

    def footprint(self, pad_pos: np.ndarray, pad_R: np.ndarray, obj_pos: np.ndarray, obj_R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return integrate_box_sdf(*self.cells, pad_R.T @ obj_R, (pad_pos - obj_pos) @ obj_R - self.center, self.half)

    def forces(self, weights: np.ndarray, obj_R: np.ndarray, target: np.ndarray, pad_R: np.ndarray) -> tuple[np.ndarray, bool]:
        local = np.zeros((77, 3), dtype=np.float64)
        if np.linalg.norm(target) < 1e-10:
            return local, True
        axes = self.faces @ obj_R.T
        weights = weights * (axes @ pad_R[:, 2] < -0.15)
        w = weights.sum(axis=1)
        use = np.flatnonzero(w)
        if not len(use):
            return local, False
        average = weights[use] @ axes
        ns = average / np.linalg.norm(average, axis=1)[:, None]
        axis = -average.sum(0) / np.linalg.norm(average.sum(0))
        axial = float(target @ axis)
        if axial >= 0.0:
            return local, False
        if np.count_nonzero(weights.sum(0)) == 1:
            tangent = target - axial * axis
            factor = min(1.0, -0.8 * axial / max(float(np.linalg.norm(tangent)), 1e-15))
            local[use] = (w[use] / w.sum())[:, None] * ((axial * axis + factor * tangent) @ pad_R)
            return local, True
        u = pad_R[:, 0] - axis * (axis @ pad_R[:, 0])
        if np.linalg.norm(u) < 0.01:
            u = pad_R[:, 1] - axis * (axis @ pad_R[:, 1])
        u /= np.linalg.norm(u)
        basis = np.column_stack((u, np.cross(axis, u), axis))
        ns = ns @ basis
        if np.any(ns[:, 2] >= 0.0):
            return local, False
        prior = ns * (axial * w[use] / (w.sum() * ns[:, 2]))[:, None]
        fit, ok, _ = infer_wrench(prior, ns, np.zeros((len(use), 2)), np.r_[target @ basis, 0.0], w[use], mu=0.8, regularization=0.001)
        local[use] = fit @ basis.T @ pad_R
        return local, bool(ok)
