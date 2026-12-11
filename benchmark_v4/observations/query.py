"""Warp geometric queries. Signed distance and normal-axis depth remain distinct."""
import numpy as np
import warp as wp
from benchmark_v4.data.geometry_catalog import GEOMETRIES, _box_mesh

@wp.func
def phi(mesh: wp.uint64, p: wp.vec3, radius: float):
    d = wp.float32(0.0)
    ok = wp.int32(1)
    if radius > 0.0:
        d = wp.length(p) - radius
    else:
        q = wp.mesh_query_point_sign_winding_number(mesh, p, 1.0)
        if q.result:
            c = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
            d = q.sign * wp.length(p - c)
        else:
            ok = 0
    return (d, ok)

@wp.kernel
def sample(mesh: wp.uint64, radius: float, points: wp.array(dtype=wp.vec3), direction: wp.vec3, distance: wp.array(dtype=float), depth: wp.array(dtype=float), normal: wp.array(dtype=wp.vec3), closest: wp.array(dtype=wp.vec3), valid: wp.array(dtype=int)):
    i = wp.tid()
    p = points[i]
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

class Query:

    def __init__(self, case, device='cuda:0'):
        self.device = device
        self.mesh = None
        self.radius = 0.0
        self.half_z = 0.001
        if case in ('sphere', 'move'):
            self.radius = 0.003 if case == 'sphere' else 0.002
            self.half_z = self.radius
        else:
            if case.startswith('dual'):
                v, f = _box_mesh((0.002, 0.004, 0.002))
                gap = 0.001 if case == 'dual_close' else 0.002
                offset = (0.002 + gap) / 2
                v = np.vstack([v + [-offset, 0, 0], v + [offset, 0, 0]])
                f = np.vstack([f, f + 8])
            else:
                g = GEOMETRIES[{'flat': 'flat_plate', 'bar0': 'rectangular_bar', 'bar45': 'rectangular_bar', 'l_shape': 'l_shape'}[case]]
                v, f = g.yawed_mesh(45 if case == 'bar45' else 0)
                self.half_z = g.half_z_m
            self.vertices = v
            self.faces = f
            self.mesh = wp.Mesh(wp.array(v, dtype=wp.vec3, device=device), wp.array(f.ravel(), dtype=int, device=device), support_winding_number=True)

    def evaluate(self, points_world, centre_world, rotation=np.eye(3), sensor_normal=np.array([0.0, 0.0, 1.0])):
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-10) or not np.isclose(np.linalg.det(rotation), 1):
            raise ValueError('rotation must be proper orthogonal')
        if not np.isclose(np.linalg.norm(sensor_normal), 1.0, rtol=0, atol=1e-10):
            raise ValueError('sensor normal must have unit length')
        points = (points_world - centre_world) @ rotation
        n = len(points)
        out = [wp.empty(n, dtype=d, device=self.device) for d in (float, float, wp.vec3, wp.vec3, int)]
        wp.launch(sample, n, inputs=[self.mesh.id if self.mesh else wp.uint64(0), self.radius, wp.array(points, dtype=wp.vec3, device=self.device), wp.vec3(*sensor_normal @ rotation), *out], device=self.device)
        wp.synchronize_device(self.device)
        d, depth, normal, closest, valid = [a.numpy() for a in out]
        valid = valid.astype(bool)
        for a in (d, depth, normal, closest):
            a[~valid] = np.nan
        return dict(distance_m=d, depth_m=depth, normal_world=normal @ rotation.T, closest_world_m=closest @ rotation.T + centre_world, valid=valid)
