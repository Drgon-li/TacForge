"""Source CAD geometry and reference-surface checks; no contact solver."""
import hashlib
from pathlib import Path
import numpy as np


STL_RECORD = np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])


def read_stl(path):
    data = Path(path).read_bytes()
    if len(data) < 84:
        raise ValueError('incomplete binary STL')
    count = int.from_bytes(data[80:84], 'little')
    if len(data) != 84 + count * 50:
        raise ValueError('expected source-locked binary STL')
    triangles = np.frombuffer(data, dtype=STL_RECORD, offset=84)['vertices'].astype(np.float64)
    if not np.isfinite(triangles).all():
        raise ValueError('nonfinite CAD coordinates')
    return triangles


def transform_triangles(triangles, scale, transform):
    t = np.asarray(transform, dtype=np.float64)
    if t.shape != (4, 4) or not np.allclose(t[3], [0, 0, 0, 1]):
        raise ValueError('expected homogeneous transform after unit conversion')
    if not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-12) or not np.isclose(np.linalg.det(t[:3, :3]), 1):
        raise ValueError('CAD registration must be a proper rigid transform')
    return (np.asarray(triangles) * scale) @ t[:3, :3].T + t[:3, 3]


def cad_status(definition):
    """Report the presence and exact identity of each required source mesh."""
    from benchmark_v4.paths import ROOT
    status = {}
    for name in ('housing', 'silicone'):
        entry = definition['meshes'][name]
        path = ROOT / 'assets/universa' / entry['file']
        if not path.is_file():
            status[name] = 'missing'
        elif hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            status[name] = 'hash_mismatch'
        else:
            status[name] = 'verified'
    return status


def mesh_triangles(definition, name):
    from benchmark_v4.paths import ROOT
    entry = definition['meshes'][name]
    path = (ROOT / 'assets/universa' / entry['file']).resolve()
    if path.parent != ROOT / 'assets/universa':
        raise ValueError('asset path must stay in the unique Universa directory')
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
        raise ValueError('CAD source hash mismatch: ' + name)
    return transform_triangles(read_stl(path), entry['scale_to_m'], entry['T_sensor_from_mesh_m'])


def vertical_intervals(triangles, uv):
    """Exact projected-triangle intersections; failure is NaN, never zero."""
    triangles = np.asarray(triangles, dtype=float)
    origin = triangles[:, 0, :2]
    e, f = triangles[:, 1, :2] - origin, triangles[:, 2, :2] - origin
    det = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
    keep = abs(det) > 1e-18
    origin, e, f, det, triangles = origin[keep], e[keep], f[keep], det[keep], triangles[keep]
    result = np.full((len(uv), 2), np.nan)
    for i, xy in enumerate(np.asarray(uv)):
        d = xy - origin
        s = (d[:, 0] * f[:, 1] - d[:, 1] * f[:, 0]) / det
        t = (e[:, 0] * d[:, 1] - e[:, 1] * d[:, 0]) / det
        inside = (s >= -1e-7) & (t >= -1e-7) & (s + t <= 1 + 1e-7)
        if inside.any():
            z = triangles[:, 0, 2] + s * (triangles[:, 1, 2] - triangles[:, 0, 2]) + t * (triangles[:, 2, 2] - triangles[:, 0, 2])
            result[i] = [z[inside].min(), z[inside].max()]
    return result


def mesh_quality(triangles):
    triangles = np.asarray(triangles)
    vertices, inverse = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    area = .5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    volume = np.einsum('ij,ij->i', triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6
    return dict(vertices=len(vertices), triangles=len(faces), boundary_edges=int((counts == 1).sum()),
                nonmanifold_edges=int((counts > 2).sum()), degenerate_triangles=int((area <= 1e-18).sum()),
                signed_volume_m3=float(volume), bounds_m=[vertices.min(0).tolist(), vertices.max(0).tolist()])


def validate_asset(definition):
    uv = np.asarray(definition['layout']['uv_m'])
    expected = np.array([[(c - 3.5) * .0025, (r - 4.5) * .0025] for r in range(10) for c in range(8)])
    if uv.shape != (80, 2) or not np.allclose(uv, expected, atol=1e-15, rtol=0):
        raise ValueError('Universa80 source coordinates/order changed')
    meshes = {name: mesh_triangles(definition, name) for name in ('housing', 'silicone')}
    quality = {name: mesh_quality(triangles) for name, triangles in meshes.items()}
    intervals = vertical_intervals(meshes['silicone'], uv)
    declared = np.asarray(definition['layout']['surface_xyz_m'])
    if not np.isfinite(intervals).all() or declared.shape != (80, 3):
        raise ValueError('all 80 source points require valid CAD surface support')
    error = abs(declared - np.c_[uv, intervals[:, 1]]).max()
    if error > 1e-10:
        raise ValueError('declared points do not match the actual silicone surface')
    shell = vertical_intervals(meshes['housing'], uv)
    clearance = np.where(np.isfinite(shell[:, 1]), intervals[:, 1] - shell[:, 1], np.nan)
    if np.any(clearance[np.isfinite(clearance)] <= 0):
        raise ValueError('housing occludes a taxel surface sample')
    passed = all(q['boundary_edges'] == q['nonmanifold_edges'] == q['degenerate_triangles'] == 0 and q['signed_volume_m3'] > 0 for q in quality.values())
    if not passed:
        raise ValueError('source mesh quality check failed')
    return dict(passed=True, sensor_id=definition['sensor_id'], channels=80, rows=10, columns=8,
                channel_order='Universa80 channel order: raw_id=row*8+column', quality=quality,
                surface_query_valid=80, surface_projection_max_error_m=float(error),
                surface_height_range_m=[float(intervals[:, 1].min()), float(intervals[:, 1].max())],
                local_vertical_thickness_range_m=[float(np.diff(intervals, axis=1).min()), float(np.diff(intervals, axis=1).max())],
                shell_clearance_at_taxels_m=float(np.nanmin(clearance)),
                scope='CAD, registration, channel coordinates, surface support and pointwise shell clearance only',
                collision_or_physical_acceptance=False, physics_steps=0, solver_changed=False,
                material_calibrated=False, electrical_wiring_verified=False)
