"""Batch the frozen SDF query over recorded poses without changing its law."""
import numpy as np
import warp as wp
from benchmark_v4.observations.query import phi, Query
from benchmark_v4.data.geometry_catalog import _box_mesh

@wp.kernel
def sample_batch(mesh: wp.uint64, radius: float, points: wp.array(dtype=wp.vec3), directions: wp.array(dtype=wp.vec3), points_per_frame: int, distance: wp.array(dtype=float), depth: wp.array(dtype=float), normal: wp.array(dtype=wp.vec3), closest: wp.array(dtype=wp.vec3), valid: wp.array(dtype=int)):
    i = wp.tid()
    p = points[i]
    direction = directions[i // points_per_frame]
    d, ok = phi(mesh, p, radius)
    cp = wp.vec3(0.0)
    nn = wp.vec3(0.0)
    if radius > 0.0:
        nn = wp.normalize(p)
        cp = radius * nn
    else:
        q = wp.mesh_query_point_sign_winding_number(mesh, p, 1.0)
        if q.result:
            cp = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
            if wp.length(p - cp) > 1e-10:
                nn = q.sign * wp.normalize(p - cp)
            else:
                nn = wp.mesh_eval_face_normal(mesh, q.face)
    delta = wp.float32(0.0)
    if ok == 1 and d < 0.0:
        low = wp.float32(0.0)
        high = wp.float32(0.0015)
        below, hit = phi(mesh, p - high * direction, radius)
        if hit == 0 or below <= 0.0:
            ok = 0
        else:
            for j in range(24):
                mid = (low + high) * 0.5
                dm, hit = phi(mesh, p - mid * direction, radius)
                if hit == 0:
                    ok = 0
                if dm < 0.0:
                    low = mid
                else:
                    high = mid
            delta = (low + high) * 0.5
    distance[i] = d
    depth[i] = delta
    valid[i] = ok
    normal[i] = nn
    closest[i] = cp

def geometry_query(s, device='cuda:0'):
    if s.get('indenter_parts'):
        from benchmark_v4.observations.universa_query import CompoundQuery
        return CompoundQuery(s['indenter_parts'],device)
    q = Query.__new__(Query)
    q.device = device
    q.mesh = None
    q.radius = s.get('radius_m', 0.0) if s['shape'] == 'sphere' else 0.0
    size = s.get('condition', {}).get('size_m')
    if size is None:
        size = [0.002, 0.004, 0.002] if s['shape'] in ('dual', 'single') else [0.012, 0.003, 0.004] if s['shape'] == 'bar' else s['size_m']
    q.half_z = q.radius or size[2] / 2
    if not q.radius:
        v, f = _box_mesh(size)
        if s['shape'] == 'dual':
            h = s['spacing_m'] / 2
            v = np.vstack((v + [-h, 0, 0], v + [h, 0, 0]))
            f = np.vstack((f, f + 8))
        q.vertices = v
        q.faces = f
        q.mesh = wp.Mesh(wp.array(v, dtype=wp.vec3, device=device), wp.array(f.ravel(), dtype=int, device=device), support_winding_number=True)
    return q

def evaluate(query, points, centers, rotations):
    centers = np.asarray(centers)
    rotations = np.asarray(rotations)
    frames = len(centers)
    n = len(points)
    if not 1 <= frames <= 40:
        raise ValueError('bounded 1 to 40-frame batch')
    if not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-10) or not np.allclose(np.linalg.det(rotations), 1.0):
        raise ValueError('rotation must be proper orthogonal')
    local = np.concatenate([(points - c) @ r for c, r in zip(centers, rotations)])
    directions = np.asarray([np.array([0.0, 0.0, 1.0]) @ r for r in rotations])
    outputs = [wp.empty(frames * n, dtype=d, device=query.device) for d in (float, float, wp.vec3, wp.vec3, int)]
    wp.launch(sample_batch, frames * n, [query.mesh.id if query.mesh else wp.uint64(0), query.radius, wp.array(local, dtype=wp.vec3, device=query.device), wp.array(directions, dtype=wp.vec3, device=query.device), n, *outputs], device=query.device)
    wp.synchronize_device(query.device)
    d, depth, normal, closest, valid = [a.numpy().reshape((frames, n) + (() if i in (0, 1, 4) else (3,))) for i, a in enumerate(outputs)]
    valid = valid.astype(bool)
    for a in (d, depth, normal, closest):
        a[~valid] = np.nan
    return dict(distance_m=d, depth_m=depth, normal_world=np.asarray([a @ r.T for a, r in zip(normal, rotations)]), closest_world_m=np.asarray([a @ r.T + c for a, r, c in zip(closest, rotations, centers)]), valid=valid)

class CachedGPUQuery:
    """Allocate once, upload only recorded poses, transfer one packed result.

    Arithmetic equivalence is verified against Query.evaluate for every sample
    before this candidate can be admitted. No dynamics is advanced here.
    """

    def __init__(self, query, points, batch_size=4):
        if batch_size not in (1, 2, 4, 8, 16, 40):
            raise ValueError('bounded batch size')
        self.query = query
        self.n = len(points)
        self.capacity = batch_size
        self.device = query.device
        self.points = wp.array(points, dtype=wp.vec3d, device=self.device)
        self.centers = wp.empty(batch_size, dtype=wp.vec3d, device=self.device)
        self.rotations = wp.empty(batch_size, dtype=wp.mat33d, device=self.device)
        self.local = wp.empty(batch_size * self.n, dtype=wp.vec3, device=self.device)
        self.directions = wp.empty(batch_size, dtype=wp.vec3, device=self.device)
        self.outputs = [wp.empty(batch_size * self.n, dtype=d, device=self.device) for d in (float, float, wp.vec3, wp.vec3, int)]
        self.packed = wp.empty((batch_size * self.n, 9), dtype=wp.float64, device=self.device)

    def evaluate(self, centers, rotations):
        from benchmark_v4.observations.query_transform import to_local, to_world
        f = len(centers)
        if not 1 <= f <= self.capacity:
            raise ValueError('batch capacity exceeded')
        if not np.allclose(np.asarray(rotations).transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-10) or not np.allclose(np.linalg.det(rotations), 1.0):
            raise ValueError('invalid rotation')
        c = np.zeros((self.capacity, 3))
        r = np.tile(np.eye(3), (self.capacity, 1, 1))
        c[:f] = centers
        r[:f] = rotations
        self.centers.assign(c)
        self.rotations.assign(r)
        size = f * self.n
        q = self.query
        wp.launch(to_local, size, [self.points, self.centers, self.rotations, self.n, self.local, self.directions], device=self.device)
        wp.launch(sample_batch, size, [q.mesh.id if q.mesh else wp.uint64(0), q.radius, self.local, self.directions, self.n, *self.outputs], device=self.device)
        wp.launch(to_world, size, [self.centers, self.rotations, self.n, *self.outputs, self.packed], device=self.device)
        wp.synchronize_device(self.device)
        a = self.packed.numpy()[:size].reshape(f, self.n, 9)
        valid = a[:, :, 8].astype(bool)
        a[~valid, :8] = np.nan
        return dict(distance_m=a[:, :, 0].astype(np.float32), depth_m=a[:, :, 1].astype(np.float32), normal_world=a[:, :, 2:5], closest_world_m=a[:, :, 5:8], valid=valid)
