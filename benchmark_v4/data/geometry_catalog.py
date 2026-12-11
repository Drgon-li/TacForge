from __future__ import annotations
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import numpy as np

@dataclass(frozen=True)
class GeometryDefinition:
    geometry_id: str
    family: str
    contact_modes: tuple[str, ...]
    dimensions_m: tuple[float, ...]
    half_z_m: float
    vertices_m: np.ndarray | None = None
    faces: np.ndarray | None = None

    @property
    def is_sphere(self) -> bool:
        return self.family == 'sphere'

    @property
    def radius_m(self) -> float | None:
        return float(self.dimensions_m[0]) if self.is_sphere else None

    @property
    def volume_m3(self) -> float:
        if self.is_sphere:
            radius = float(self.dimensions_m[0])
            return 4.0 * math.pi * radius ** 3 / 3.0
        if self.vertices_m is None or self.faces is None:
            raise ValueError(f'{self.geometry_id} has no closed mesh')
        vertices = np.asarray(self.vertices_m, dtype=np.float64)
        faces = np.asarray(self.faces, dtype=np.int64)
        volume = 0.0
        for a, b, c in faces:
            volume += float(np.dot(vertices[a], np.cross(vertices[b], vertices[c]))) / 6.0
        return abs(volume)

    def yawed_mesh(self, yaw_deg: float=0.0) -> tuple[np.ndarray, np.ndarray]:
        if self.is_sphere or self.vertices_m is None or self.faces is None:
            raise ValueError(f'{self.geometry_id} does not use a mesh')
        vertices = np.asarray(self.vertices_m, dtype=np.float64).copy()
        angle = math.radians(float(yaw_deg))
        cosine, sine = (math.cos(angle), math.sin(angle))
        rotation = np.asarray([[cosine, -sine], [sine, cosine]], dtype=np.float64)
        vertices[:, :2] = vertices[:, :2] @ rotation.T
        return (vertices, np.asarray(self.faces, dtype=np.int64).copy())

    def bounding_size_m(self, yaw_deg: float=0.0) -> tuple[float, float, float]:
        if self.is_sphere:
            diameter = 2.0 * float(self.dimensions_m[0])
            return (diameter, diameter, diameter)
        vertices, _ = self.yawed_mesh(yaw_deg)
        extent = vertices.max(axis=0) - vertices.min(axis=0)
        return tuple((float(value) for value in extent))

    def mesh_sha256(self, yaw_deg: float=0.0) -> str | None:
        if self.is_sphere:
            return None
        vertices, faces = self.yawed_mesh(yaw_deg)
        digest = hashlib.sha256()
        digest.update(vertices.astype('<f8', copy=False).tobytes())
        digest.update(faces.astype('<i8', copy=False).tobytes())
        return digest.hexdigest()

def _box_mesh(size_xyz_m: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = (0.5 * float(value) for value in size_xyz_m)
    vertices = np.asarray([[-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz], [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]], dtype=np.float64)
    faces = np.asarray([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]], dtype=np.int64)
    return (vertices, faces)

def _prism_mesh(base_yz: np.ndarray, length_m: float) -> tuple[np.ndarray, np.ndarray]:
    base = np.asarray(base_yz, dtype=np.float64)
    if base.shape[0] < 3 or base.shape[1] != 2:
        raise ValueError('prism base must be [N,2] in [y,z]')
    half = 0.5 * float(length_m)
    left = np.column_stack([np.full(len(base), -half), base])
    right = np.column_stack([np.full(len(base), half), base])
    vertices = np.vstack([left, right])
    count = len(base)
    faces: list[tuple[int, int, int]] = []
    for index in range(1, count - 1):
        faces.append((0, index + 1, index))
        faces.append((count, count + index, count + index + 1))
    for index in range(count):
        nxt = (index + 1) % count
        faces.append((index, nxt, count + nxt))
        faces.append((index, count + nxt, count + index))
    return (vertices, np.asarray(faces, dtype=np.int64))

def _horizontal_cylinder_mesh(length_m: float, radius_m: float, sides: int=32) -> tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(0.0, 2.0 * math.pi, int(sides), endpoint=False)
    base = np.column_stack([radius_m * np.cos(angles), radius_m * np.sin(angles)])
    return _prism_mesh(base, length_m)

def _capsule_mesh(total_length_m: float, radius_m: float, rings: int=12, sides: int=32) -> tuple[np.ndarray, np.ndarray]:
    cylinder_half = 0.5 * float(total_length_m) - float(radius_m)
    if cylinder_half <= 0.0:
        raise ValueError('capsule total length must exceed its diameter')
    if int(rings) < 2 or int(sides) < 8:
        raise ValueError('capsule mesh needs at least two hemisphere rings and eight sides')
    angles = np.linspace(0.0, 2.0 * math.pi, int(sides), endpoint=False)
    ring_rows: list[np.ndarray] = []
    for theta in np.linspace(-0.5 * math.pi, 0.0, int(rings) + 1)[1:]:
        x = -cylinder_half + radius_m * math.sin(theta)
        radial = radius_m * math.cos(theta)
        ring_rows.append(np.column_stack([np.full(int(sides), x), radial * np.cos(angles), radial * np.sin(angles)]))
    for theta in np.linspace(0.0, 0.5 * math.pi, int(rings) + 1)[:-1]:
        x = cylinder_half + radius_m * math.sin(theta)
        radial = radius_m * math.cos(theta)
        ring_rows.append(np.column_stack([np.full(int(sides), x), radial * np.cos(angles), radial * np.sin(angles)]))
    vertices = np.vstack([np.asarray([[-cylinder_half - radius_m, 0.0, 0.0]]), *ring_rows, np.asarray([[cylinder_half + radius_m, 0.0, 0.0]])])
    faces: list[tuple[int, int, int]] = []
    first_ring = 1
    last_ring = 1 + len(ring_rows) - 1
    for column in range(int(sides)):
        nxt = (column + 1) % int(sides)
        faces.append((0, first_ring + nxt, first_ring + column))
    for row in range(len(ring_rows) - 1):
        for column in range(int(sides)):
            nxt = (column + 1) % int(sides)
            a = first_ring + row * int(sides) + column
            b = first_ring + row * int(sides) + nxt
            c = first_ring + (row + 1) * int(sides) + nxt
            d = first_ring + (row + 1) * int(sides) + column
            faces.extend(((a, b, c), (a, c, d)))
    right_pole = len(vertices) - 1
    last_start = first_ring + (len(ring_rows) - 1) * int(sides)
    for column in range(int(sides)):
        nxt = (column + 1) % int(sides)
        faces.append((last_start + column, last_start + nxt, right_pole))
    return (vertices, np.asarray(faces, dtype=np.int64))

def _l_mesh(outer_m: float=0.006, arm_m: float=0.002, height_m: float=0.004) -> tuple[np.ndarray, np.ndarray]:
    half = 0.5 * outer_m
    outline = np.asarray([[-half, -half], [half, -half], [half, -half + arm_m], [-half + arm_m, -half + arm_m], [-half + arm_m, half], [-half, half]], dtype=np.float64)
    bottom = np.column_stack([outline, np.full(len(outline), -0.5 * height_m)])
    top = np.column_stack([outline, np.full(len(outline), 0.5 * height_m)])
    vertices = np.vstack([bottom, top])
    faces = np.asarray([[0, 1, 2], [0, 2, 3], [0, 3, 5], [3, 4, 5], [6, 8, 7], [6, 9, 8], [6, 11, 9], [9, 11, 10], [0, 6, 7], [0, 7, 1], [1, 7, 8], [1, 8, 2], [2, 8, 9], [2, 9, 3], [3, 9, 10], [3, 10, 4], [4, 10, 11], [4, 11, 5], [5, 11, 6], [5, 6, 0]], dtype=np.int64)
    return (vertices, faces[:, ::-1].copy())

def _tri_pyramid_mesh(edge_m: float=0.012, height_m: float=0.006) -> tuple[np.ndarray, np.ndarray]:
    low_y = -math.sqrt(3.0) * edge_m / 6.0
    high_y = math.sqrt(3.0) * edge_m / 3.0
    vertices = np.asarray([[-0.5 * edge_m, low_y, -0.5 * height_m], [0.5 * edge_m, low_y, -0.5 * height_m], [0.0, high_y, -0.5 * height_m], [0.0, 0.0, 0.5 * height_m]], dtype=np.float64)
    faces = np.asarray([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    return (vertices, faces)

def _definition(geometry_id: str, family: str, modes: tuple[str, ...], dimensions: tuple[float, ...], half_z: float, mesh: tuple[np.ndarray, np.ndarray] | None=None) -> GeometryDefinition:
    vertices, faces = (None, None) if mesh is None else mesh
    return GeometryDefinition(geometry_id, family, modes, dimensions, half_z, vertices, faces)
GEOMETRIES = {'flat_cube': _definition('flat_cube', 'box', ('plane',), (0.006, 0.006, 0.006), 0.003, _box_mesh((0.006, 0.006, 0.006))), 'flat_plate': _definition('flat_plate', 'box', ('plane',), (0.01, 0.008, 0.002), 0.001, _box_mesh((0.01, 0.008, 0.002))), 'sphere': _definition('sphere', 'sphere', ('point', 'curved'), (0.003,), 0.003), 'cylinder': _definition('cylinder', 'horizontal_cylinder', ('line', 'curved'), (0.01, 0.005), 0.0025, _horizontal_cylinder_mesh(0.01, 0.0025)), 'rectangular_bar': _definition('rectangular_bar', 'box', ('plane', 'oriented'), (0.012, 0.003, 0.004), 0.002, _box_mesh((0.012, 0.003, 0.004))), 'triangular_prism': _definition('triangular_prism', 'triangular_prism', ('line', 'edge'), (0.01, 0.005, 0.004), 0.002, _prism_mesh(np.asarray([[0.0, -0.002], [0.0025, 0.002], [-0.0025, 0.002]]), 0.01)), 'capsule': _definition('capsule', 'capsule', ('line', 'curved', 'rounded'), (0.011, 0.005), 0.0025, _capsule_mesh(0.011, 0.0025)), 'l_shape': _definition('l_shape', 'l_shape', ('non-convex', 'corner', 'oriented'), (0.006, 0.006, 0.004, 0.002), 0.002, _l_mesh()), 'tri_pyramid': _definition('tri_pyramid', 'tri_pyramid', ('corner', 'complex'), (0.012, 0.006), 0.003, _tri_pyramid_mesh())}
CORE_GEOMETRIES = ('flat_cube', 'flat_plate', 'sphere', 'cylinder', 'rectangular_bar', 'triangular_prism', 'capsule')
GEOMETRY_OOD = ('l_shape', 'tri_pyramid')
ORIENTATION_OOD_GEOMETRIES = ('flat_plate', 'cylinder', 'rectangular_bar', 'triangular_prism', 'l_shape')
PILOT_GEOMETRIES = ('flat_plate', 'sphere', 'cylinder', 'l_shape')

def geometry_definition(geometry_id: str) -> GeometryDefinition:
    try:
        return GEOMETRIES[str(geometry_id)]
    except KeyError as exc:
        raise ValueError(f'unknown Benchmark V2 geometry {geometry_id!r}') from exc

def write_obj(path: Path, vertices_m: np.ndarray, faces: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ['# Benchmark V2 deterministic SI mesh']
    lines.extend((f'v {x:.17g} {y:.17g} {z:.17g}' for x, y, z in np.asarray(vertices_m)))
    lines.extend((f'f {int(a) + 1} {int(b) + 1} {int(c) + 1}' for a, b, c in np.asarray(faces)))
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path
