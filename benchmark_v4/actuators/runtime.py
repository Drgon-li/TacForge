"""Shared runtime adapters, 2D Voronoi face allocation, and native backend bridges."""

from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay, cKDTree

from benchmark_v4.paths import configure_isaac


def clip_polygon_2d(poly: np.ndarray, normal: np.ndarray, limit: float) -> np.ndarray:
    """Clip a 2D polygon against the half-space dot(p, normal) <= limit."""
    if len(poly) == 0:
        return poly
    signed = poly @ normal - limit
    prev = np.roll(poly, 1, axis=0)
    old = np.roll(signed, 1)
    out = []
    for a, b, da, db in zip(prev, poly, old, signed):
        if (da < 0) != (db < 0):
            out.append(a + (b - a) * da / (da - db))
        if db <= 0:
            out.append(b)
    return np.asarray(out, dtype=np.float64)


def polygon_area_2d(poly: np.ndarray) -> float:
    if len(poly) <= 2:
        return 0.0
    return float(
        abs(np.dot(poly[:, 0], np.roll(poly[:, 1], 1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], 1))) * 0.5
    )


class FaceMap:
    """Exact projected Voronoi-area partition of 3D triangles onto a 2D taxel grid."""

    def __init__(self, xy: np.ndarray):
        self.xy = np.asarray(xy, dtype=np.float64)
        self.tree = cKDTree(self.xy)
        self.indptr, self.neighbors = Delaunay(self.xy).vertex_neighbor_vertices

    def assign(self, tris: np.ndarray, values: np.ndarray, out: np.ndarray) -> None:
        pts = tris[:, :, :2].astype(np.float64)
        hits = self.tree.query(pts.reshape(-1, 2))[1].reshape(-1, 3)
        simple = (hits == hits[:, :1]).all(1)
        np.add.at(out, hits[simple, 0], values[simple])
        for tri, vec in zip(pts[~simple], values[~simple]):
            center = tri.mean(0)
            radius = float(np.linalg.norm(tri - center, axis=1).max())
            cand = self.tree.query_ball_point(center, float(self.tree.query(center)[0]) + 2.0 * radius + 1e-10)
            weights = []
            for i in cand:
                site = self.xy[i]
                poly = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
                uv_edge = tri[1:] - tri[0]
                for j in self.neighbors[self.indptr[i] : self.indptr[i + 1]]:
                    n = self.xy[j] - site
                    poly = clip_polygon_2d(poly, uv_edge @ n, float((site + 0.5 * n - tri[0]) @ n))
                    if len(poly) < 3:
                        break
                weights.append(polygon_area_2d(poly))
            tot = float(sum(weights))
            if not np.isclose(tot, 0.5, rtol=1e-7, atol=1e-10):
                raise ValueError("Degenerate face or incomplete projected Voronoi area")
            np.add.at(out, cand, (np.asarray(weights, dtype=np.float64)[:, None] / tot) * vec)


class Region:
    """Curved or planar pad surface region with exact 3D triangle Voronoi partitioning."""

    def __init__(self, body: str, sites: np.ndarray, bases: np.ndarray, uv: np.ndarray, verts: np.ndarray, faces: np.ndarray | None, channels: np.ndarray):
        self.body = body
        self.sites = np.asarray(sites, dtype=np.float64)
        self.bases = np.asarray(bases, dtype=np.float64)
        self.uv = np.asarray(uv, dtype=np.float64)
        self.verts = np.asarray(verts, dtype=np.float64)
        self.faces = None if faces is None else np.asarray(faces, dtype=np.int32)
        self.channels = np.asarray(channels, dtype=np.int64)
        self.tree = cKDTree(self.sites)

    def distribute(
        self,
        tri: np.ndarray,
        vec: np.ndarray,
        out: np.ndarray,
        inward: np.ndarray | None = None,
        min_front_cosine: float | None = None,
    ) -> np.ndarray:
        outside = np.zeros(3, dtype=np.float64)
        near = self.tree.query(tri.reshape(-1, 3))[1].reshape(-1, 3)
        same = (near == near[:, :1]).all(1)
        accepted = same.copy()
        if inward is not None:
            assert min_front_cosine is not None
            accepted &= (inward * self.bases[near[:, 0], :, 2]).sum(1) <= -min_front_cosine
            outside += vec[same & ~accepted].sum(0)
        np.add.at(out, self.channels[near[accepted, 0]], vec[accepted])
        for face in np.flatnonzero(~same):
            t, v = tri[face], vec[face]
            center = t.mean(0)
            radius = float(np.linalg.norm(t - center, axis=1).max())
            candidates = self.tree.query_ball_point(center, float(self.tree.query(center)[0]) + 2.0 * radius + 1e-10)
            weights = []
            for j in candidates:
                poly = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
                for k in candidates:
                    if j == k:
                        continue
                    n = self.sites[k] - self.sites[j]
                    diff = t[1:] - t[0]
                    poly = clip_polygon_2d(poly, diff @ n, float(((self.sites[j] + self.sites[k]) * 0.5 - t[0]) @ n))
                    if len(poly) < 3:
                        break
                weights.append(polygon_area_2d(poly))
            tot = float(sum(weights))
            if abs(tot - 0.5) > 1e-7:
                raise ValueError(("incomplete face", tot))
            shares = (np.asarray(weights, dtype=np.float64)[:, None] / tot) * v
            cells = np.asarray(candidates, dtype=np.int64)
            if inward is not None:
                assert min_front_cosine is not None
                front = (self.bases[cells, :, 2] @ inward[face]) <= -min_front_cosine
                outside += shares[~front].sum(0)
                cells, shares = cells[front], shares[front]
            np.add.at(out, self.channels[cells], shares)
        return outside


def closed_skin(points: np.ndarray, normals: np.ndarray, faces: np.ndarray, thickness: float) -> tuple[np.ndarray, np.ndarray]:
    """Extrude an open front surface mesh along -normals into a closed shell."""
    faces = np.array(faces, copy=True)
    orientation = np.sum(
        np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
        * normals[faces].mean(1),
        axis=1,
    )
    faces[orientation < 0] = faces[orientation < 0, ::-1]
    edges: set[tuple[int, int]] = set()
    for tri in faces:
        for a, b in zip(tri, np.roll(tri, -1)):
            if (b, a) in edges:
                edges.remove((b, a))
            else:
                edges.add((a, b))
    n = len(points)
    walls = [[b, a, a + n] for a, b in edges] + [[b, a + n, b + n] for a, b in edges]
    return np.vstack([points, points - thickness * normals]), np.vstack([faces, faces[:, ::-1] + n, walls])


def bind_sensor_tree(builder, joints: list[int]) -> None:
    """Attach newly added prismatic taxel joints to the parent robot articulation."""
    if not joints:
        return
    child_owner = {body: builder.joint_articulation[j] for j, body in enumerate(builder.joint_child) if j < joints[0]}
    owners = {child_owner[builder.joint_parent[j]] for j in joints}
    if len(owners) != 1:
        raise ValueError("Sensor parents must share one robot tree")
    owner = owners.pop()
    if owner < 0 or owner != builder.articulation_count - 1:
        raise ValueError("Expected contiguous append to the last robot articulation")
    if joints != list(range(joints[0], joints[-1] + 1)):
        raise ValueError("Noncontiguous spring joints")
    for j in joints:
        if builder.joint_articulation[j] != -1:
            raise ValueError("Spring joint already grouped")
        builder.joint_articulation[j] = owner


def contact_array(solver) -> np.ndarray:
    """Export live GPU MJWarp contact rows as an (N, 23) packed array using TacForge native backend."""
    import warp as wp

    configure_isaac("isaac_hydroelastic")
    from isaac_tacforge.backends.contact_readback import _pack

    d = solver.mjw_data
    if d.nworld != 1:
        raise ValueError("Single-world contact recorder required")
    n = int(d.nacon.numpy()[0])
    if n > d.naconmax or int(d.nefc.numpy()[0]) > d.njmax:
        raise RuntimeError("Native contact/constraint buffer overflow")
    if n == 0:
        return np.empty((0, 23), dtype=np.float32)
    if solver.mj_model.ngeom >= 2**24:
        raise ValueError("Contact ID exceeds exact packed float range")
    if not hasattr(solver, "_itf_contact_export"):
        cap = d.naconmax
        device = solver.model.device
        solver._itf_contact_export = (
            wp.array(np.arange(cap, dtype=np.int32), dtype=int, device=device),
            wp.empty(cap, dtype=wp.spatial_vector, device=device),
            wp.empty((cap, 23), dtype=float, device=device),
        )
    ids, force, packed = solver._itf_contact_export
    solver._mujoco_warp.contact_force(solver.mjw_model, d, ids, False, force)
    wp.launch(
        _pack,
        n,
        [d.nacon, d.contact.geom, d.contact.dist, d.contact.pos, d.contact.frame, force, d.contact.friction, packed],
        device=solver.model.device,
    )
    arr = packed[:n].numpy()
    if not np.isfinite(arr).all():
        raise RuntimeError("Nonfinite native contact export")
    return arr


def install_hydro_runtime(solver, contacts, pipe, damping_time_s: float, dt_s: float, tangent_law: str = "implicit_velocity") -> None:
    """Install TacForge native hydroelastic compliance and exact CUDA-graph step wrappers."""
    configure_isaac("isaac_hydroelastic")
    from isaac_tacforge.backends.gpu_step import install_exact_collision, install_exact_step
    from isaac_tacforge.backends.hydro_units import install

    install(solver, contacts, damping_time_s, dt_s=dt_s, tangent_law=tangent_law)
    install_exact_step(solver)
    install_exact_collision(pipe)


def solved_tip_contacts(solver) -> list[tuple]:
    """Read solved contact forces between sensor_element_* and target_* geoms."""
    import mujoco

    configure_isaac("isaac_spring_balls")
    from isaac_tacforge.backends.contact_readback import read_contacts

    m = solver.mj_model
    if not hasattr(solver, "_itf_geom_shape_labels"):
        if solver.newton_shape_to_mjc_geom is None:
            solver._create_inverse_shape_mapping()
        mapping = solver.newton_shape_to_mjc_geom.numpy().reshape(-1)
        solver._itf_geom_shape_labels = {
            int(g): solver.model.shape_label[i] for i, g in enumerate(mapping) if int(g) >= 0
        }
    labels = solver._itf_geom_shape_labels
    all_contacts = read_contacts(solver)
    solver._itf_last_contacts = all_contacts
    rows = []
    for contact_index, (g0, g1, dist, pos, frame, f) in enumerate(all_contacts):
        names = [labels.get(g, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "") for g in (g0, g1)]
        sid = next((i for i, x in enumerate(names) if "sensor_element_" in x), None)
        if sid is None or "target_" not in names[1 - sid]:
            continue
        force = frame.T @ f[:3] * (1.0 if sid == 1 else -1.0)
        torque = frame.T @ f[3:] * (1.0 if sid == 1 else -1.0)
        element = int(names[sid].split("sensor_element_")[1].split("/")[0].split("_")[0])
        mu = (
            solver._itf_native_mu[contact_index].copy()
            if not solver.use_mujoco_cpu
            else np.asarray(solver.mj_data.contact[contact_index].friction[:2]).copy()
        )
        rows.append((element, pos, frame, force, torque, dist, float(f[0]), g0, g1, mu))
    return rows
