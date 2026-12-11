"""Self-contained O10 continuous pad Voronoi proxy, config loader, and object geometry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull, cKDTree


def _find_o10_subdir(o10_dir: Path, name: str, required_file: str) -> Path:
    direct = o10_dir / name
    if (direct / required_file).is_file():
        return direct
    if o10_dir.is_dir():
        for child in sorted(o10_dir.iterdir()):
            candidate = child / name
            if child.is_dir() and (candidate / required_file).is_file():
                return candidate
    return direct


def load_o10_config(o10_dir: Path, object_name: str = "cylinder") -> tuple[dict[str, Any], dict[str, Any], Path]:
    """Load O10 local configuration, hand contract, and scene USDA from the user asset dir."""
    if object_name not in ("box", "cylinder", "mallet"):
        raise ValueError("Expected box, cylinder, or mallet")
    cfg_root = _find_o10_subdir(o10_dir, "configs", "simulation.json")
    assets_root = _find_o10_subdir(o10_dir, "assets", "hand.json")
    config = json.loads((cfg_root / f"{object_name}.json").read_text(encoding="utf-8"))
    config.update(json.loads((cfg_root / "simulation.json").read_text(encoding="utf-8")))
    hand = json.loads((assets_root / "hand.json").read_text(encoding="utf-8"))
    scene = o10_dir / "reference" / object_name / "grasp_scene.usda"
    return config, hand, scene


def load_o10_joint_limits(o10_dir: Path) -> dict[str, Any]:
    assets_root = _find_o10_subdir(o10_dir, "assets", "joint_limits.json")
    return json.loads((assets_root / "joint_limits.json").read_text(encoding="utf-8"))


def mallet_parts(spec: dict[str, Any]) -> tuple[float, float, np.ndarray]:
    r, h = spec["radius"], spec["shaft_height"]
    x, y, z = spec["head_size"]
    volumes = np.array([np.pi * r * r * h, x * y * z], dtype=np.float64)
    shaft_mass, head_mass = spec["mass"] * volumes / volumes.sum()
    com = (shaft_mass * h / 2.0 + head_mass * (h + z / 2.0)) / spec["mass"]
    shaft_z, head_z = h / 2.0 - com, h + z / 2.0 - com
    shaft_I = shaft_mass * np.array([(3 * r * r + h * h) / 12.0] * 2 + [r * r / 2.0])
    head_I = head_mass / 12.0 * np.array([y * y + z * z, x * x + z * z, x * x + y * y])
    I = shaft_I + head_I + (shaft_mass * shaft_z**2 + head_mass * head_z**2) * np.array([1.0, 1.0, 0.0])
    return float(-shaft_z), float(-head_z), I


def vertical_extent(spec: dict[str, Any], xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(xyzw, dtype=np.float64).T
    row = np.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), axis=-1)
    if spec["shape"] == "box":
        return np.abs(row) @ (np.asarray(spec["size"], dtype=np.float64) / 2.0)
    radial = spec["radius"] * np.linalg.norm(row[:, :2], axis=1)
    if spec["shape"] == "mallet":
        shaft, head, _ = mallet_parts(spec)
        return np.maximum(
            radial + spec["shaft_height"] / 2.0 * np.abs(row[:, 2]) - shaft * row[:, 2],
            np.abs(row) @ (np.asarray(spec["head_size"], dtype=np.float64) / 2.0) - head * row[:, 2],
        )
    return radial + spec["height"] / 2.0 * np.abs(row[:, 2])


def _clip(poly: np.ndarray, n: np.ndarray, limit: float) -> np.ndarray:
    out = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        da, db = float(a @ n - limit), float(b @ n - limit)
        if da <= 0.0:
            out.append(a)
        if (da < 0.0 < db) or (db < 0.0 < da):
            out.append(a + (b - a) * da / (da - db))
    return np.asarray(out, dtype=np.float64)


class O10Pad:
    """Bounded Voronoi surface mesh and quadrature for an O10 tactile pad."""

    def __init__(self, surface: dict[str, Any], thickness: float = 0.0015):
        balls = surface["balls"]
        self.parent = surface["parent"]
        self.offset = int(surface["offset"])
        self.count = len(balls)
        self.origin = np.asarray(surface["site_position"], dtype=np.float64)
        self.basis = np.asarray(surface["site_rotation"], dtype=np.float64)
        normals = np.array([b["normal"] for b in balls], dtype=np.float64) @ self.basis
        poles = np.array([np.asarray(b["position"]) + b["radius"] * np.asarray(b["normal"]) for b in balls], dtype=np.float64)
        poles = (poles - self.origin) @ self.basis
        centres = poles[:, :2]
        tree = cKDTree(centres)
        pitch = float(np.median(tree.query(centres, k=2)[0][:, 1]))

        def height(uv: tuple[float, float]) -> float:
            uv_arr = np.asarray(uv, dtype=np.float64)
            distance = np.linalg.norm(uv_arr - centres, axis=1)
            weight = 1.0 / np.maximum(distance / pitch, 1.0e-8) ** 4
            tangent_z = poles[:, 2] - np.sum((uv_arr - centres) * normals[:, :2], axis=1) / normals[:, 2]
            return float(np.average(tangent_z, weights=weight))

        rim = ConvexHull(centres).equations
        radius = min(float(b["radius"]) for b in balls)
        vertices: list[list[float]] = []
        ids: dict[tuple[float, float], int] = {}
        faces: list[list[int]] = []
        owners: list[int] = []

        def vertex(uv) -> int:
            key = tuple(np.round(uv, 10))
            if key not in ids:
                ids[key] = len(vertices)
                vertices.append([*key, height(key)])
            return ids[key]

        for i, center in enumerate(centres):
            r = pitch * 0.67
            poly = center + r * np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
            for equation in rim:
                poly = _clip(poly, equation[:2], radius - float(equation[2]))
            for j in sorted(tree.query_ball_point(center, 3.0 * r)):
                if j != i:
                    n = centres[j] - center
                    poly = _clip(poly, n, float(n @ ((centres[j] + center) * 0.5)))
            middle = vertex(center)
            ring = [vertex(uv) for uv in poly]
            for a, b in zip(ring, ring[1:] + ring[:1]):
                if len({middle, a, b}) == 3:
                    faces.append([middle, a, b])
                    owners.append(i)

        verts_arr = np.asarray(vertices, dtype=np.float64)
        self.top = verts_arr @ self.basis.T + self.origin
        self.faces = np.asarray(faces, dtype=np.int32)
        self.owner = np.asarray(owners, dtype=np.int64)
        tri = self.top[self.faces]
        area_vector = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) * 0.5
        area = np.linalg.norm(area_vector, axis=1)
        if np.any(area <= 0.0) or np.any(area_vector @ self.basis[:, 2] <= 0.0):
            raise ValueError(f"Invalid top mesh: {self.parent}")
        self.sample_normal = np.repeat(area_vector / area[:, None], 3, axis=0)
        bary = np.full((3, 3), 1.0 / 6.0)
        np.fill_diagonal(bary, 2.0 / 3.0)
        self.samples = np.einsum("ij,tjk->tik", bary, tri).reshape(-1, 3)
        self.area = np.repeat(area / 3.0, 3)
        self.channel = np.repeat(self.owner, 3)
        nv = len(verts_arr)
        sides: dict[tuple[int, int], bool] = {}
        for face in faces:
            for a, b in zip(face, np.roll(face, -1)):
                if (b, a) in sides:
                    del sides[(b, a)]
                else:
                    sides[(a, b)] = True
        walls = [t for a, b in sides for t in ([a, b + nv, b], [a, a + nv, b + nv])]
        self.mesh_vertices = np.vstack([self.top, self.top - thickness * self.basis[:, 2]])
        self.mesh_faces = np.vstack([self.faces, self.faces[:, ::-1] + nv, walls]).astype(np.int32)
