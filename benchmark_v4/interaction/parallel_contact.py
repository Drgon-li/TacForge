"""Flat OP3 jaws. Two 20 x 25 mm arrays with independent non-sensing support."""

import warp as wp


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
    idx = ids[s]
    w = b[s]
    p = q[idx[0]] * w[0] + q[idx[1]] * w[1] + q[idx[2]] * w[2]
    h = int(-1)
    for j in range(2):
        k = 2 * clock[0] + j
        r = frame[k] * (p - orig[k])
        if wp.abs(r[0]) < 0.019 and r[1] > -0.017 and r[1] < 0.023 and r[2] < 0.001 and r[2] > -0.009:
            h = j
    if h != owner[s] or h < 0:
        memory[s] = wp.vec3(0.0)
    owner[s] = h
    if h >= 0:
        item = wp.atomic_add(size, 0, 1)
        if item < cap:
            active[item] = s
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
    sites: wp.array(dtype=wp.vec3),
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
    # Signed distance to the nearest face of the solid finger behind the array.
    side = 0.018 - wp.abs(x)
    side_n = wp.vec3(wp.where(x > 0.0, 1.0, -1.0), 0.0, 0.0)
    if wp.min(0.016 + y, 0.022 - y) < side:
        side = wp.min(0.016 + y, 0.022 - y)
        side_n = wp.vec3(0.0, wp.where(y > 0.003, 1.0, -1.0), 0.0)
    if side <= 0.0 or r[2] >= 0.0:
        memory[s] = wp.vec3(0.0)
        return
    row = int(wp.floor((y + 0.0125) / 0.0025))
    col = int(wp.floor((x + 0.010) / 0.0025))
    slot = pad * 81 + 80
    depth = -r[2] - 0.0001
    n = wp.vec3(0.0, 0.0, 1.0)
    kn = float(6.67e8)
    if row >= 0 and row < 10 and col >= 0 and col < 8:
        ch = 8 * row + col
        slot = pad * 81 + ch
        if kind == 1:
            origin = sites[ch]
            u = wp.where(x > origin[0], 0.000625, -0.000625)
            h = wp.where(y > origin[1], 0.000625, -0.000625)
            d = r - (origin + wp.vec3(u, h, -0.000625 - stroke[slot]))
            cap = 0.000625 - wp.length(d)
            depth = -r[2] - 0.00035
            if cap > depth and d[2] > 0.0:
                depth = cap
                n = wp.normalize(d)
            else:
                slot = pad * 81 + 80
        elif kind == 2:
            depth = -r[2]
            kn = 5.0e9
        else:
            # SDF of a shallow rectangular sheet joined to the backing.
            edge = wp.min(0.010 - wp.abs(x), 0.0125 - wp.abs(y))
            depth = wp.max(depth, wp.min(-r[2], edge))
            if edge < -r[2] and edge > -r[2] - 0.0001:
                if 0.010 - wp.abs(x) < 0.0125 - wp.abs(y):
                    n = wp.vec3(wp.where(x > 0.0, 1.0, -1.0), 0.0, 0.0)
                else:
                    n = wp.vec3(0.0, wp.where(y > 0.0, 1.0, -1.0), 0.0)
                slot = pad * 81 + 80
    if side < depth:
        depth = side
        n = side_n
        slot = pad * 81 + 80
    A = wp.max(0.0, -0.5 * wp.dot(R * wp.cross(q[j] - q[i], q[k] - q[i]), n)) * weights[s]
    if depth <= 0.0 or A <= 0.0:
        memory[s] = wp.vec3(0.0)
        return
    vel = v[i] * w[0] + v[j] * w[1] + v[k] * w[2]
    # The guide is translational; no change of the local basis during a step.
    du = R * (vel * dt - (orig[ix + 2] - orig[ix]))
    if kind == 1 and slot % 81 < 80:
        du += wp.vec3(0.0, 0.0, speed[slot] * dt)
    disp = memory[s] + du
    disp -= wp.dot(disp, n) * n
    kt = float(2.30e8)
    pressure = kn * depth
    disp *= wp.min(1.0, 0.5 * pressure / (kt * wp.max(1.0e-16, wp.length(disp))))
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
