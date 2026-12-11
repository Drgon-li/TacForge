"""Isolated arithmetic candidate: same area-contact law, stable quaternion rotation.

Cross-product rotation preserves the axial component for a pure yaw even when
float32 q has a small norm error. No stiffness, damping, friction or area change.
Only opt-in diagnostic use until full validation. Frozen sources stay untouched.
"""
import types
import warp as wp
from contact import compute_friction, orthonormal_basis, mat32, point_motion
from solver import skew

@wp.func
def stable_rotate(q: wp.quat, x: wp.vec3):
    v = wp.vec3(q[0], q[1], q[2])
    return x + 2.0 * wp.cross(v, wp.cross(v, x) + q[3] * x)

@wp.func
def force(a: wp.vec3i, u: wp.vec3, cp: wp.vec3, nlocal: wp.vec3, area: float, body: int, x: wp.array[wp.vec3], xp: wp.array[wp.vec3], q: wp.array[wp.transform], qp: wp.array[wp.transform], dt: float, k: float, c: float, eps: float):
    p = u[0] * x[a[0]] + u[1] * x[a[1]] + u[2] * x[a[2]]
    previous = u[0] * xp[a[0]] + u[1] * xp[a[1]] + u[2] * xp[a[2]]
    target = wp.transform_get_translation(q[body]) + stable_rotate(wp.transform_get_rotation(q[body]), cp)
    n = stable_rotate(wp.transform_get_rotation(q[body]), nlocal)
    rotated_point = stable_rotate(wp.transform_get_rotation(q[body]), cp)
    gap = wp.dot(p - rotated_point, n) - wp.dot(wp.transform_get_translation(q[body]), n) - 3.5e-05
    f = wp.vec3(0.0)
    h = wp.mat33(0.0)
    fn = float(0.0)
    if gap < 0.0:
        dp = u[0] * (x[a[0]] - xp[a[0]]) + u[1] * (x[a[1]] - xp[a[1]]) + u[2] * (x[a[2]] - xp[a[2]])
        dx = dp - point_motion(q[body], qp[body], cp)
        vn = wp.dot(dx, n) / dt
        fn = area * (-k * gap - c * wp.min(vn, 0.0))
        kn = area * k
        if vn < 0.0:
            kn += area * c / dt
        e0, e1 = orthonormal_basis(n)
        T = mat32(e0[0], e1[0], e0[1], e1[1], e0[2], e1[2])
        ft, ht = compute_friction(0.5, fn, T, wp.transpose(T) * dx, eps * dt)
        f = fn * n + ft
        h = kn * wp.outer(n, n) + ht
    return (f, h, fn, target)

@wp.kernel
def on_particles(ids: wp.array[wp.vec3i], w: wp.array[wp.vec3], cp: wp.array[wp.vec3], n: wp.array[wp.vec3], area: wp.array[float], body: int, x: wp.array[wp.vec3], xp: wp.array[wp.vec3], q: wp.array[wp.transform], qp: wp.array[wp.transform], dt: float, k: float, c: float, eps: float, colors: wp.array[int], color: int, fout: wp.array[wp.vec3], hout: wp.array[wp.mat33]):
    i = wp.tid()
    a = ids[i]
    u = w[i]
    f, h, fn, t = force(a, u, cp[i], n[i], area[i], body, x, xp, q, qp, dt, k, c, eps)
    if fn > 0.0:
        for j in range(3):
            if colors[a[j]] == color:
                wp.atomic_add(fout, a[j], u[j] * f)
                wp.atomic_add(hout, a[j], u[j] * u[j] * h)

@wp.kernel
def on_body_chunk(ids: wp.array[wp.vec3i], w: wp.array[wp.vec3], cp: wp.array[wp.vec3], n: wp.array[wp.vec3], area: wp.array[float], body: int, x: wp.array[wp.vec3], xp: wp.array[wp.vec3], q: wp.array[wp.transform], qp: wp.array[wp.transform], dt: float, k: float, c: float, eps: float, com: wp.array[wp.vec3], fout: wp.array[wp.vec3], tout: wp.array[wp.vec3], ll: wp.array[wp.mat33], al: wp.array[wp.mat33], aa: wp.array[wp.mat33]):
    first = wp.tid() * 16
    F = wp.vec3(0.0)
    T = wp.vec3(0.0)
    LL = wp.mat33(0.0)
    AL = wp.mat33(0.0)
    AA = wp.mat33(0.0)
    active = int(0)
    center = wp.transform_point(q[body], com[body])
    for j in range(16):
        i = first + j
        if i < ids.shape[0]:
            f, h, fn, target = force(ids[i], w[i], cp[i], n[i], area[i], body, x, xp, q, qp, dt, k, c, eps)
            if fn > 0.0:
                active = 1
                r = target - center
                S = skew(r)
                F -= f
                T += wp.cross(r, -f)
                LL += h
                AL += S * h
                AA += S * h * wp.transpose(S)
    if active:
        wp.atomic_add(fout, body, F)
        wp.atomic_add(tout, body, T)
        wp.atomic_add(ll, body, LL)
        wp.atomic_add(al, body, AL)
        wp.atomic_add(aa, body, AA)

@wp.kernel
def read(ids: wp.array[wp.vec3i], w: wp.array[wp.vec3], cp: wp.array[wp.vec3], n: wp.array[wp.vec3], area: wp.array[float], body: int, x: wp.array[wp.vec3], xp: wp.array[wp.vec3], q: wp.array[wp.transform], qp: wp.array[wp.transform], dt: float, k: float, c: float, eps: float, owner: wp.array[int], channel: wp.array[int], loads: wp.array2d[float], pad: wp.array[wp.vec3], samples: wp.array[wp.vec3]):
    i = wp.tid()
    f, h, fn, target = force(ids[i], w[i], cp[i], n[i], area[i], body, x, xp, q, qp, dt, k, c, eps)
    wp.atomic_add(loads, owner[i], channel[i], fn)
    wp.atomic_add(pad, owner[i], -f)
    samples[i] = -f

@wp.kernel
def sample_normal(samples: wp.array[wp.vec3], normals: wp.array[wp.vec3], q: wp.array[wp.transform], body: int, out: wp.array[float]):
    i = wp.tid()
    out[i] = -wp.dot(samples[i], stable_rotate(wp.transform_get_rotation(q[body]), normals[i]))

def install(ac):

    def particles(self, s, state, color, dt):
        wp.launch(on_particles, self.n, self.args(s, state, dt) + [s.model.particle_colors, color, s.particle_forces, s.particle_hessians])

    def bodies(self, s, state, group, dt):
        if group.ptr == self.group_ptr:
            wp.launch(on_body_chunk, (self.n + 15) // 16, self.args(s, state, dt) + [s.model.body_com, s.body_forces, s.body_torques, s.body_hessian_ll, s.body_hessian_al, s.body_hessian_aa])

    def read_cb(self, s, state, dt):
        self.loads.zero_()
        self.pad_force.zero_()
        wp.launch(read, self.n, self.args(s, state, dt) + [self.owner, self.channel, self.loads, self.pad_force, self.samples])
        wp.launch(sample_normal, self.n, [self.samples, self.normal, state.body_q, self.body, self.sample_normal])
    ac.particles = types.MethodType(particles, ac)
    ac.bodies = types.MethodType(bodies, ac)
    ac.read = types.MethodType(read_cb, ac)
