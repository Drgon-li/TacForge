"""Loads on the soft body. UVN is the co-rotating sensor chart with N pointing out."""

import warp as wp
from .distance import grid_interp


@wp.kernel
def prepare(
    q: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    m: wp.array(dtype=float),
    f: wp.array(dtype=wp.vec3),
    cm: wp.array(dtype=wp.vec3),
    prior: wp.array(dtype=wp.vec3),
    loads: wp.array(dtype=wp.vec3d),
    weight: float,
    gt: float,
    dt: float,
):
    i = wp.tid()
    # Mass-relative drag damps deformation without supporting the weight of the object.
    vi = v[i]
    p = q[i]
    damp = -65.0 * m[i] * (vi - cm[0])
    table = wp.vec3(0.0)
    if gt > 0.0 and p[2] < 0.0:
        w = 5500.0
        fn = m[i] * wp.max(0.0, -w * w * p[2] - 1.25 * w * vi[2])
        slip = prior[i] + wp.vec3(vi[0], vi[1], 0.0) * dt
        slip *= wp.min(1.0, 0.55 * fn / (m[i] * w * w * 0.15 * wp.max(1.0e-16, wp.length(slip))))
        prior[i] = slip
        table = wp.vec3(0.0, 0.0, fn) - slip * (m[i] * w * w * 0.15)
        wp.atomic_add(loads, 0, wp.vec3d(table) * wp.float64(weight))
    else:
        prior[i] = wp.vec3(0.0)
    f[i] = damp + table - wp.vec3(0.0, 0.0, m[i] * gt)


@wp.kernel
def accumulate(
    q: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    m: wp.array(dtype=float),
    f: wp.array(dtype=wp.vec3),
    fixed: wp.array(dtype=int),
    pos: wp.array(dtype=wp.vec3d),
    new_cm: wp.array(dtype=wp.vec3),
    mass: float,
    loads: wp.array(dtype=wp.vec3d),
    weight: float,
    start: wp.array(dtype=wp.vec3),
    bad: wp.array(dtype=int),
    dt: wp.float64,
):
    i = wp.tid()
    if fixed[i] == 0:
        pos[i] += wp.vec3d(v[i]) * dt
        wp.atomic_add(new_cm, 0, v[i] * (m[i] / mass))
    else:
        wp.atomic_add(loads, 1, -wp.vec3d(f[i]) * wp.float64(weight))
    q[i] = wp.vec3(pos[i])
    if wp.length(q[i] - start[i]) > 0.00059:
        wp.atomic_add(bad, 0, 1)


@wp.kernel
def advance(clock: wp.array(dtype=int), cm: wp.array(dtype=wp.vec3), new_cm: wp.array(dtype=wp.vec3)):
    clock[0] += 1
    cm[0] = new_cm[0]
    new_cm[0] = wp.vec3(0.0)


@wp.kernel
def broad(
    q: wp.array(dtype=wp.vec3),
    ids: wp.array(dtype=wp.vec3i),
    b: wp.array(dtype=wp.vec3),
    frame: wp.array(dtype=wp.mat33),
    orig: wp.array(dtype=wp.vec3),
    pads: int,
    clock: wp.array(dtype=int),
    memory: wp.array(dtype=wp.vec3),
    owner: wp.array(dtype=int),
    active: wp.array(dtype=int),
    size: wp.array(dtype=int),
    cap: int,
    bad: wp.array(dtype=int),
    extra: float,
):
    s = wp.tid()
    t = ids[s]
    w = b[s]
    p = q[t[0]] * w[0] + q[t[1]] * w[1] + q[t[2]] * w[2]
    h = int(-1)
    for j in range(pads):
        k = 2 * clock[0] + j
        r = frame[k] * (p - orig[k])
        if (
            wp.abs(r[0]) < 0.01491 + extra
            and wp.abs(r[1]) < 0.01791 + extra
            and r[2] < 0.00091 + extra
            and r[2] > -0.006
        ):
            h = j
    if h != owner[s] or h < 0:
        memory[s] = wp.vec3(0.0)
    owner[s] = h
    if h >= 0:
        a = wp.atomic_add(size, 0, 1)
        if a < cap:
            active[a] = s
        else:
            wp.atomic_add(bad, 1, 1)


@wp.kernel
def interact(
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
    height: wp.array2d(dtype=float),
    lo: wp.vec3,
    pitch: float,
    offset: wp.array(dtype=float),
    stroke: wp.array(dtype=float),
    speed: wp.array(dtype=float),
    reaction: wp.array(dtype=wp.vec3),
    area_out: wp.array(dtype=float),
    moment: wp.array(dtype=wp.vec3),
    subcell: wp.array(dtype=wp.vec3),
    bad: wp.array(dtype=int),
    dt: float,
    weight: float,
    kind: int,
    cad_rim: int,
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
    ix = 2 * clock[0] + pad
    R = frame[ix]
    p = q[i] * w[0] + q[j] * w[1] + q[k] * w[2]
    r = R * (p - orig[ix])
    x = r[0]
    y = r[1]
    if wp.abs(x) >= 0.014 or wp.abs(y) >= 0.017 or r[2] > 0.00003:
        memory[s] = wp.vec3(0.0)
        return
    u = int(wp.floor((x + 0.010) / 0.0025))
    vv = int(wp.floor((y + 0.0125) / 0.0025))
    ch = int(80)
    if 0 <= u and u < 8 and 0 <= vv and vv < 10:
        ch = vv * 8 + u
    slot = pad * 81 + ch
    n = wp.vec3(0.0, 0.0, 1.0)
    depth = float(0.0)
    kn = float(6.67e8)
    kt = float(2.30e8)
    if kind == 0 or (ch == 80 and cad_rim == 1):
        # A folded object may wrap around a passive, vertical silicone sidewall.
        # The nearest CAD surface supplies the support normal, not a sensor value.
        if r[2] < lo[2]:
            wp.atomic_add(bad, 3, 1)
            return
        val = grid_interp(field, (r - lo) / pitch)
        depth = -val[0]
        n = wp.normalize(wp.vec3(val[1], val[2], val[3]))
    elif kind == 1:
        # Non-instrumented silicone outside the spring array and the recessed
        # substrate between spherical caps are separate mechanical reactions.
        # Neither is assigned to a slider or to the tactile image.
        if ch == 80:
            a = (x - lo[0]) / pitch
            hy = (y - lo[1]) / pitch
            l = int(wp.floor(a))
            h = int(wp.floor(hy))
            sa = a - float(l)
            sd = hy - float(h)
            depth = (
                (1.0 - sa) * ((1.0 - sd) * height[l, h] + sd * height[l, h + 1])
                + sa * ((1.0 - sd) * height[l + 1, h] + sd * height[l + 1, h + 1])
                - r[2]
            )
        else:
            col = wp.floor((x + 0.010) / 0.00125)
            row = wp.floor((y + 0.0125) / 0.00125)
            c = wp.vec3(
                -0.010 + 0.00125 * (col + 0.5),
                -0.0125 + 0.00125 * (row + 0.5),
                offset[ch] - 0.000625 - stroke[slot],
            )
            d = r - c
            length = wp.length(d)
            depth = 0.000625 - length
            back = -0.00035 - r[2]
            if back > depth:
                depth = back
                slot = pad * 81 + 80
            else:
                if depth > 0.0 and d[2] <= 0.0:
                    wp.atomic_add(bad, 2, 1)
                    return
                n = wp.normalize(d)
    else:
        a = (x - lo[0]) / pitch
        hy = (y - lo[1]) / pitch
        l = int(wp.floor(a))
        h = int(wp.floor(hy))
        sa = a - float(l)
        sd = hy - float(h)
        z = (1.0 - sa) * ((1.0 - sd) * height[l, h] + sd * height[l, h + 1]) + sa * (
            (1.0 - sd) * height[l + 1, h] + sd * height[l + 1, h + 1]
        )
        depth = z - r[2]
        kn = 5.0e9
    if depth <= 0.0:
        memory[s] = wp.vec3(0.0)
        return
    A = wp.max(0.0, -0.5 * wp.dot(R * wp.cross(q[j] - q[i], q[k] - q[i]), n)) * weights[s]
    if A <= 0.0:
        memory[s] = wp.vec3(0.0)
        return
    # Relative displacement evaluated in the sliding/rotating chart.
    vel = v[i] * w[0] + v[j] * w[1] + v[k] * w[2]
    du = R * ((vel * dt) - (orig[ix + 2] - orig[ix])) + (frame[ix + 2] - R) * (p - orig[ix])
    if kind == 1 and slot % 81 < 80:
        du += wp.vec3(0.0, 0.0, speed[slot] * dt)
    disp = memory[s] + du
    disp -= wp.dot(disp, n) * n
    pressure = kn * depth
    disp *= wp.min(1.0, 0.5 * pressure / (kt * wp.max(1.0e-16, wp.length(disp))))
    memory[s] = disp
    F = A * (pressure * n - kt * disp)
    W = wp.transpose(R) * F
    wp.atomic_add(f, i, w[0] * W)
    wp.atomic_add(f, j, w[1] * W)
    wp.atomic_add(f, k, w[2] * W)
    wp.atomic_sub(reaction, slot, F)
    wp.atomic_add(area_out, slot, A * weight)
    wp.atomic_sub(moment, pad, wp.cross(r, F) * weight)
    if kind == 0 and ch != 80:
        sub = wp.clamp(int(wp.floor((x + 0.010) / 0.000625)), 0, 31) + 32 * wp.clamp(
            int(wp.floor((y + 0.0125) / 0.000625)), 0, 39
        )
        wp.atomic_sub(subcell, 1280 * pad + sub, F * weight)


@wp.kernel
def tally(
    reaction: wp.array(dtype=wp.vec3),
    stroke: wp.array(dtype=float),
    speed: wp.array(dtype=float),
    F: wp.array(dtype=wp.vec3d),
    G: wp.array(dtype=wp.vec3d),
    frames: wp.array(dtype=wp.mat33),
    clock: wp.array(dtype=int),
    bad: wp.array(dtype=int),
    kind: int,
    dt: float,
    weight: float,
):
    i = wp.tid()
    force = reaction[i]
    if kind == 1 and i % 81 < 80:
        speed[i] += (
            dt
            * (-force[2] - 25000.0 * stroke[i] - 2.0 * 0.85 * wp.sqrt(25000.0 * 0.0007) * speed[i])
            / 0.0007
        )
        stroke[i] += speed[i] * dt
        if wp.abs(stroke[i]) > 0.0002:
            wp.atomic_add(bad, 4, 1)
    F[i] += wp.vec3d(force) * wp.float64(weight)
    G[i] += wp.vec3d(wp.transpose(frames[clock[0] * 2 + i // 81]) * force) * wp.float64(weight)
    reaction[i] = wp.vec3(0.0)


@wp.kernel
def cavity_size(
    pos: wp.array(dtype=wp.vec3d), ids: wp.array(dtype=wp.vec3i), volume: wp.array(dtype=wp.float64)
):
    f = ids[wp.tid()]
    wp.atomic_sub(volume, 0, wp.dot(pos[f[0]], wp.cross(pos[f[1]], pos[f[2]])) / wp.float64(6.0))


@wp.kernel
def cavity_load(
    pos: wp.array(dtype=wp.vec3d),
    ids: wp.array(dtype=wp.vec3i),
    volume: wp.array(dtype=wp.float64),
    v0: wp.float64,
    f: wp.array(dtype=wp.vec3),
):
    tri = ids[wp.tid()]
    i = tri[0]
    j = tri[1]
    k = tri[2]
    p = wp.float64(101325.0) * (v0 / volume[0] - wp.float64(1.0))
    force = wp.vec3(-p / wp.float64(6.0) * wp.cross(pos[j] - pos[i], pos[k] - pos[i]))
    wp.atomic_add(f, i, force)
    wp.atomic_add(f, j, force)
    wp.atomic_add(f, k, force)
