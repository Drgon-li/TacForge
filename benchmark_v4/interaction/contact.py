"""O10 chart sampled from the 18 / 16 measured poles. V4.2 pressure and slider laws."""

import warp as wp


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
    poles: wp.array2d(dtype=wp.vec3),
    stroke: wp.array(dtype=float),
    speed: wp.array(dtype=float),
    reaction: wp.array(dtype=wp.vec3),
    area_out: wp.array(dtype=float),
    moment: wp.array(dtype=wp.vec3),
    bad: wp.array(dtype=int),
    dt: float,
    weight: float,
    kind: int,
    obs: wp.array2d(dtype=wp.vec3d),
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
    if wp.abs(x) > 0.006 or y < -0.0155 or y > 0.0035 or r[2] > 0.00025:
        memory[s] = wp.vec3(0.0)
        return
    # Project onto the fitted sagittal curve. The envelope is rounded at both sides.
    row = int(8) - pad
    for m in range(8):
        if m < 8 - pad and y < 0.5 * (poles[pad, 2 * m][1] + poles[pad, 2 * m + 2][1]):
            row = wp.min(m, row)
    ch = 2 * row + int(x > 0.0)
    slot = pad * 81 + ch
    B = poles[pad, ch]
    # Cubic Hermite profile through pole heights and measured tangents, 25 um samples.
    idx = wp.clamp(int(wp.floor((y + 0.016) * 40000.0)), 0, 798)
    a = wp.clamp((y + 0.016) * 40000.0 - float(idx), 0.0, 1.0)
    h = (1.0 - a) * field[pad, idx, 0] + a * field[pad, idx + 1, 0]
    z = h[0] - x * x / 0.026
    n = wp.normalize(wp.vec3(x / 0.013, -h[1], 1.0))
    depth = (z - r[2]) * n[2]
    kn = float(6.67e8)
    kt = float(2.30e8)
    if kind == 2:
        depth = z - r[2]
        kn = 5.0e9  # local curved column axis
    elif kind == 1:
        # Four independently sampled spherical caps per slider, a passive recessed stop.
        u = B[0] + wp.where(x > B[0], 0.000625, -0.000625)
        vv = B[1] + wp.where(y > B[1], 0.000625, -0.000625)
        a1 = wp.clamp(int(wp.round((vv + 0.016) * 40000.0)), 0, 799)
        c = wp.vec3(u, vv, field[pad, a1, 0][0] - u * u / 0.026 - 0.000625 - stroke[slot])
        d = r - c
        cap = 0.000625 - wp.length(d)
        depth -= 0.00035 * n[2]
        if cap > depth and d[2] > 0.0:
            n = wp.normalize(d)
            depth = cap
        else:
            slot = pad * 81 + 80
    # Intersect the front profile with the housing sides. A swept sample
    # crossing an edge must start at zero pressure even behind the tip.
    edge = 0.006 - wp.abs(x)
    lateral = wp.vec3(wp.where(x >= 0.0, 1.0, -1.0), 0.0, 0.0)
    if 0.0035 - y < edge:
        edge = 0.0035 - y
        lateral = wp.vec3(0.0, 1.0, 0.0)
    if y + 0.0155 < edge:
        edge = y + 0.0155
        lateral = wp.vec3(0.0, -1.0, 0.0)
    width = 0.00050
    if depth > edge - width:
        u = wp.clamp(0.5 + 0.5 * (depth - edge) / width, 0.0, 1.0)
        depth = (1.0 - u) * depth + u * edge - width * u * (1.0 - u)
        n = wp.normalize((1.0 - u) * n + u * lateral)
        if u > 0.5:
            slot = pad * 81 + 80
            kn = 6.67e8
    if depth <= 0.0:
        memory[s] = wp.vec3(0.0)
        return
    A = wp.max(0.0, -0.5 * wp.dot(R * wp.cross(q[j] - q[i], q[k] - q[i]), n)) * weights[s]
    if A <= 0.0:
        memory[s] = wp.vec3(0.0)
        return
    vel = v[i] * w[0] + v[j] * w[1] + v[k] * w[2]
    du = R * ((vel * dt) - (orig[ix + 2] - orig[ix])) + (frame[ix + 2] - R) * (p - orig[ix])
    if kind == 1 and slot % 81 < 80:
        du += wp.vec3(0.0, 0.0, speed[slot] * dt)
    disp = memory[s] + du
    disp -= wp.dot(disp, n) * n
    pressure = kn * depth
    disp *= wp.min(1.0, 1.0 * pressure / (kt * wp.max(1.0e-16, wp.length(disp))))
    memory[s] = disp
    F = A * (pressure * n - kt * disp)
    W = wp.transpose(R) * F
    # active[] contains each surface quadrature point at most once per step.
    if obs.shape[0] > 1:
        key = (pad * 2 + int(slot % 81 == 80)) * ids.shape[0] + s
        weight7 = wp.float64(weight)
        a7 = wp.vec3d(F) * weight7
        b7 = wp.vec3d(W) * weight7
        d7 = wp.length(a7)
        obs[key, 0] += a7
        obs[key, 1] += b7
        obs[key, 2] += wp.vec3d(r) * d7
        obs[key, 3] += wp.vec3d(p) * d7
        obs[key, 4] += wp.cross(wp.vec3d(r), a7)
        obs[key, 5] += wp.cross(wp.vec3d(p), b7)
        obs[key, 6] += wp.vec3d(d7, wp.float64(0.0), wp.float64(0.0))
    wp.atomic_add(f, i, w[0] * W)
    wp.atomic_add(f, j, w[1] * W)
    wp.atomic_add(f, k, w[2] * W)
    wp.atomic_sub(reaction, slot, F)
    wp.atomic_add(area_out, slot, A * weight)
    wp.atomic_sub(moment, pad, wp.cross(r, F) * weight)


@wp.kernel
def compact7(
    obs: wp.array2d(dtype=wp.vec3d),
    keys: wp.array(dtype=int),
    dense: wp.array2d(dtype=wp.vec3d),
    count: wp.array(dtype=int),
):
    k = wp.tid()
    if obs[k, 6][0] > wp.float64(0.0):
        j = wp.atomic_add(count, 0, 1)
        keys[j] = k
        for d in range(7):
            dense[j, d] = obs[k, d]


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
        if wp.abs(r[0]) < 0.007 and -0.0165 < r[1] and r[1] < 0.0045 and r[2] < 0.00125 and r[2] > -0.012:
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
