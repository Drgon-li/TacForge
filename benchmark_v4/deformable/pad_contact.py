"""Direct tiled top faces and a dynamic tetrahedral pad in the finger frame.

Both methods apply the contact quadrature load to the object. For the compliant
pad the opposite loads drive the actual pad DOFs before the next contact query.
"""

import numpy as np
import warp as wp
from .distance import grid_interp
from .geometry import ROOT
from .footprint import quadrants, to_chart


@wp.struct
class Rubber:
    lookup: wp.array2d(dtype=wp.vec3i)
    rest: wp.array(dtype=wp.vec3)
    x: wp.array(dtype=wp.vec3)
    constitutive_x: wp.array(dtype=wp.vec3)
    vel: wp.array(dtype=wp.vec3)
    loads: wp.array(dtype=wp.vec3)
    sum_load: wp.array(dtype=wp.vec3d)
    nodes: int
    area_readout: int
    centroid: wp.array(dtype=wp.vec3)
    sum_centroid: wp.array(dtype=wp.vec3d)


@wp.struct
class Hit:
    ids: wp.vec3i
    bary: wp.vec3


@wp.func
def locate(p: Rubber, u: float, v: float):
    i = wp.clamp(int(wp.floor(u * 1000.0 + 14.0)), 0, 27)
    j = wp.clamp(int(wp.floor(v * 1000.0 + 17.0)), 0, 33)
    h = Hit()
    h.ids = wp.vec3i(-1)
    for k in range(2):
        tri = p.lookup[i * 34 + j, k]
        if tri[0] >= 0:
            a = p.rest[tri[0]]
            b = p.rest[tri[1]] - a
            c = p.rest[tri[2]] - a
            d = b[0] * c[1] - b[1] * c[0]
            y = ((u - a[0]) * c[1] - (v - a[1]) * c[0]) / d
            z = ((v - a[1]) * b[0] - (u - a[0]) * b[1]) / d
            if y >= -0.00001 and z >= -0.00001 and y + z <= 1.00001:
                h.ids = tri
                h.bary = wp.vec3(1.0 - y - z, y, z)
                return h
    return h


@wp.func
def sample(a: wp.array(dtype=wp.vec3), h: Hit, offset: int):
    return (
        h.bary[0] * a[offset + h.ids[0]]
        + h.bary[1] * a[offset + h.ids[1]]
        + h.bary[2] * a[offset + h.ids[2]]
    )


@wp.kernel
def surface_contact(
    q: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    f: wp.array(dtype=wp.vec3),
    ids: wp.array(dtype=wp.vec3i),
    b: wp.array(dtype=wp.vec3),
    weights: wp.array(dtype=float),
    frame: wp.array(dtype=wp.mat33),
    orig: wp.array(dtype=wp.vec3),
    clock: wp.array(dtype=int),
    memory: wp.array(dtype=wp.vec3),
    owner: wp.array(dtype=int),
    active: wp.array(dtype=int),
    size: wp.array(dtype=int),
    field: wp.array3d(dtype=wp.vec4),
    lo: wp.vec3,
    pitch: float,
    offset: wp.array(dtype=float),
    reaction: wp.array(dtype=wp.vec3),
    area_out: wp.array(dtype=float),
    moment: wp.array(dtype=wp.vec3),
    bad: wp.array(dtype=int),
    dt: float,
    weight: float,
    p: Rubber,
    fem: int,
):
    job = wp.tid()
    if job >= size[0]:
        return
    s = active[job]
    pad = owner[s]
    t = ids[s]
    i = t[0]
    j = t[1]
    k = t[2]
    w = b[s]
    ix = clock[0] * 2 + pad
    world = q[i] * w[0] + q[j] * w[1] + q[k] * w[2]
    R = frame[ix]
    r = R * (world - orig[ix])
    margin = float(0.0)
    if fem == 1:
        margin = 0.0005
    if wp.abs(r[0]) >= 0.014 + margin or wp.abs(r[1]) >= 0.017 + margin or r[2] > margin:
        memory[s] = wp.vec3(0.0)
        return
    local = r
    skin_velocity = wp.vec3(0.0)
    hit = Hit()
    base = pad * p.nodes
    if fem == 1:
        # Invert the deformed local in-plane chart. The final barycentrics
        # are used both for evaluating the moving pad and returning the load.
        for repeat in range(3):
            hit = locate(p, local[0], local[1])
            if hit.ids[0] < 0:
                memory[s] = wp.vec3(0.0)
                return
            local = r - sample(p.x, hit, base)
        skin_velocity = sample(p.vel, hit, base)
    col = int(wp.floor((local[0] + 0.010) / 0.0025))
    row = int(wp.floor((local[1] + 0.0125) / 0.0025))
    ch = int(80)
    if 0 <= col and col < 8 and 0 <= row and row < 10:
        ch = row * 8 + col
    n = wp.vec3(0.0, 0.0, 1.0)
    kn = float(6.67e8)
    depth = float(0.0)
    if ch == 80:
        # Passive silicone beyond the 8x10 taxels, with its own reaction bin.
        if wp.abs(local[0]) >= 0.014 or wp.abs(local[1]) >= 0.017 or local[2] > 0.0:
            memory[s] = wp.vec3(0.0)
            return
        if local[2] < lo[2]:
            wp.atomic_add(bad, 3, 1)
            return
        val = grid_interp(field, (local - lo) / pitch)
        depth = -val[0]
        n = wp.normalize(wp.vec3(val[1], val[2], val[3]))
    elif fem == 1:
        depth = sample(p.rest, hit, 0)[2] - local[2]
        kn = 5.0e9
    else:
        # 2.5 mm square BOX top faces, heights from the individual CAD samples.
        # Internal walls are excluded. There is one and only one owner per sample.
        depth = offset[ch] - local[2]
    A = wp.max(0.0, -0.5 * wp.dot(R * wp.cross(q[j] - q[i], q[k] - q[i]), n)) * weights[s]
    if depth <= 0.0 or A <= 0.0:
        memory[s] = wp.vec3(0.0)
        return
    vel = v[i] * w[0] + v[j] * w[1] + v[k] * w[2]
    du = (
        R * ((vel * dt) - (orig[ix + 2] - orig[ix]))
        + (frame[ix + 2] - R) * (world - orig[ix])
        - skin_velocity * dt
    )
    disp = memory[s] + du
    disp -= wp.dot(disp, n) * n
    pressure = kn * depth
    kt = float(2.30e8)
    disp *= wp.min(1.0, 0.5 * pressure / (kt * wp.max(1.0e-16, wp.length(disp))))
    memory[s] = disp
    F = A * (pressure * n - kt * disp)
    W = wp.transpose(R) * F
    wp.atomic_add(f, i, w[0] * W)
    wp.atomic_add(f, j, w[1] * W)
    wp.atomic_add(f, k, w[2] * W)
    if fem == 1:
        for a in range(3):
            wp.atomic_sub(p.loads, base + hit.ids[a], F * hit.bary[a])
    wp.atomic_sub(moment, pad, wp.cross(r, F) * weight)
    slot = pad * 81 + ch
    if p.area_readout == 1 and ch != 80:
        # All feedback above still uses the original material quadrature
        # site. The passive mechanical reaction remains in its own bin.
        wp.atomic_sub(p.centroid, pad * 80 + ch, F)
        edge_u = wp.clamp(int(wp.floor((local[0] + 0.010) / 0.0025 + 0.5)), 1, 7)
        edge_v = wp.clamp(int(wp.floor((local[1] + 0.0125) / 0.0025 + 0.5)), 1, 9)
        center = wp.vec2(local[0] - 0.0025 * float(edge_u - 4), local[1] - 0.0025 * float(edge_v - 5))
        # The regular barycentric subdivision consists of two opposite
        # orientations. b[0]*n has fractional part 1/3 or 2/3.
        scale = wp.sqrt(weights[s])
        a0 = w[0] / scale
        if a0 - wp.floor(a0) > 0.5:
            scale = -scale
        u = hit.ids[0]
        v1 = hit.ids[1]
        v2 = hit.ids[2]
        e1 = p.rest[v1] - p.rest[u]
        e2 = p.rest[v2] - p.rest[u]
        d1 = e1 + (p.x[base + v1] - p.x[base + u])
        d2 = e2 + (p.x[base + v2] - p.x[base + u])
        det0 = e1[0] * e2[1] - e1[1] * e2[0]
        det = d1[0] * d2[1] - d1[1] * d2[0]
        if det * det0 <= 0.0:
            wp.atomic_add(bad, 7, 1)
            return
        a1 = to_chart(R * ((q[j] - q[i]) * scale), e1, e2, d1, d2, 1.0 / det)
        a2 = to_chart(R * ((q[k] - q[i]) * scale), e1, e2, d1, d2, 1.0 / det)
        first = center - (a1 + a2) / 3.0
        second = first + a1
        third = first + a2
        if (
            wp.max(
                wp.length(first - center), wp.max(wp.length(second - center), wp.length(third - center))
            )
            >= 0.00125
        ):
            wp.atomic_add(bad, 7, 1)
            return
        # Only internal edges split loads. The contact law already decided
        # whether this site belongs to the active patch or the passive rim.
        share = quadrants(first, second, third)
        start = pad * 81 + (edge_v - 1) * 8 + edge_u - 1
        for z in range(4):
            if share[z] > 0.0:
                loc = start + (z // 2) * 8 + z % 2
                wp.atomic_sub(reaction, loc, share[z] * F)
                wp.atomic_add(area_out, loc, A * weight * share[z])
        return
    wp.atomic_sub(reaction, slot, F)
    wp.atomic_add(area_out, slot, A * weight)


@wp.kernel
def update_velocity(
    p: Rubber,
    ptr: wp.array(dtype=int),
    cols: wp.array(dtype=int),
    blocks: wp.array(dtype=wp.mat33),
    mass: wp.array(dtype=float),
    fixed: int,
    dt: float,
    avg: float,
):
    t = wp.tid()
    node = t % p.nodes
    base = t - node
    if p.area_readout == 1 and node < 80:
        site = (t // p.nodes) * 80 + node
        p.sum_centroid[site] += wp.vec3d(p.centroid[site]) * wp.float64(avg)
        p.centroid[site] = wp.vec3(0.0)
    if node < fixed:
        return
    g = p.loads[t]
    p.sum_load[t] += wp.vec3d(g) * wp.float64(avg)
    p.loads[t] = wp.vec3(0.0)
    for idx in range(ptr[node], ptr[node + 1]):
        g -= blocks[idx] * p.constitutive_x[base + cols[idx]]
    p.vel[t] = (p.vel[t] + dt * g / mass[node]) / (1.0 + dt * 1600.0)


@wp.kernel
def advance_pad(p: Rubber, bad: wp.array(dtype=int), dt: float, beta: float):
    t = wp.tid()
    p.x[t] += dt * p.vel[t]
    # Kelvin-Voigt in the pad frame. Contact always uses the physical x, vel.
    # Assemble -K(x + beta*v) with one sparse matvec per substep.
    p.constitutive_x[t] = p.x[t] + beta * p.vel[t]
    if wp.length(p.x[t]) > 0.00050 or not wp.isfinite(p.x[t][2]):
        wp.atomic_add(bad, 6, 1)


class Pad:
    def __init__(self, pads, dt, fem, beta=0.0, area_readout=False):
        p = self.state = Rubber()
        p.area_readout = int(area_readout)
        if not fem:
            p.nodes = 0
            return
        self.pads = pads
        self.beta = float(beta)
        with np.load(ROOT / "pad_tet.npz") as data:
            self.q = data["q"]
            self.tet = data["tet"]
            self.fixed = int(data["nfixed"])
            self.mass = data["mass"]
            assert dt < 0.5 * float(data["dt_bound"])
            # Sufficient bound for each free linear pad mode (no external contact).
            omega_bound = 2.0 / float(data["dt_bound"])
            if not (self.beta >= 0 and dt * (dt + 2 * self.beta) * omega_bound**2 < 4.0):
                raise ValueError("Pad viscous coefficient outside the linear stability bound")
            self.args = [
                wp.array(data["ptr"], dtype=int),
                wp.array(data["cols"], dtype=int),
                wp.array(data["blocks"], dtype=wp.mat33),
                wp.array(self.mass, dtype=float),
                self.fixed,
            ]
            p.lookup = wp.array(data["lookup"], dtype=wp.vec3i)
            p.rest = wp.array(self.q, dtype=wp.vec3)
        p.nodes = len(self.q)
        self.count = len(self.q) * pads
        p.x = wp.zeros(self.count, dtype=wp.vec3)
        p.constitutive_x = wp.zeros_like(p.x)
        p.vel = wp.zeros_like(p.x)
        p.loads = wp.zeros_like(p.x)
        p.sum_load = wp.zeros(self.count, dtype=wp.vec3d)
        p.centroid = wp.zeros(80 * pads, dtype=wp.vec3)
        p.sum_centroid = wp.zeros(80 * pads, dtype=wp.vec3d)
        self.det = np.linalg.det(self.q[self.tet[:, 1:]] - self.q[self.tet[:, :1]])
        self.saved = {
            "pad_rest_uvn_m": self.q,
            "pad_tets": self.tet,
            "pad_mass_kg": self.mass,
            "pad_fixed": np.arange(len(self.q)) < self.fixed,
            "pad_surface_displacement_m": [],
            "pad_surface_velocity_m_s": [],
            "min_pad_J": [],
            "pad_integrated_load_uvn_N": [],
        }
        if area_readout:
            self.saved["centroid_uvn_N"] = []

    def integrate(self, dt, weight, bad):
        wp.launch(update_velocity, self.count, [self.state, *self.args, dt, weight])
        wp.launch(advance_pad, self.count, [self.state, bad, dt, self.beta])

    def record(self, expected):
        p = self.state
        dx = p.x.numpy().reshape(self.pads, -1, 3)
        vel = p.vel.numpy().reshape(dx.shape)
        load = p.sum_load.numpy().reshape(dx.shape).sum(1)
        if not (np.isfinite(dx).all() and np.isfinite(vel).all() and not dx[:, : self.fixed].any()):
            raise RuntimeError("invalid pad state")
        J = []
        for x in dx:
            a = x + self.q
            J.append(np.min(np.linalg.det(a[self.tet[:, 1:]] - a[self.tet[:, :1]]) / self.det))
        if min(J) <= 0.0:
            raise RuntimeError(("inverted pad", J))
        np.testing.assert_allclose(load, expected, rtol=1.0e-4, atol=2.0e-6)
        self.saved["min_pad_J"].append(J)
        self.saved["pad_surface_displacement_m"].append(dx[:, -self.fixed :].copy())
        self.saved["pad_surface_velocity_m_s"].append(vel[:, -self.fixed :].copy())
        self.saved["pad_integrated_load_uvn_N"].append(load)
        if p.area_readout:
            self.saved["centroid_uvn_N"].append(p.sum_centroid.numpy().reshape(self.pads, 80, 3).copy())
