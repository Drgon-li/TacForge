"""Conservative subtriangle clipping on the FEM pad's material chart."""

import warp as wp


@wp.func
def sublevel(a: float, b: float, c: float):
    # Area fraction where a linear coordinate is negative. The two cuts
    # on the edges at the isolated vertex scale its triangle by t1*t2.
    lo = wp.min(a, wp.min(b, c))
    hi = wp.max(a, wp.max(b, c))
    if hi <= 0.0:
        return 1.0
    if lo >= 0.0:
        return 0.0
    mid = wp.max(wp.min(a, b), wp.min(wp.max(a, b), c))
    if mid >= 0.0:
        return (lo / (lo - mid)) * (lo / (lo - hi))
    return 1.0 - (hi / (hi - mid)) * (hi / (hi - lo))


@wp.func
def quadrants(A: wp.vec2, B: wp.vec2, C: wp.vec2):
    # Intersect with both half planes. A separate product of row and
    # column fractions would lose the correlation near a taxel corner.
    left = sublevel(A[0], B[0], C[0])
    down = sublevel(A[1], B[1], C[1])
    both = left * down
    if left > 0.0 and left < 1.0 and down > 0.0 and down < 1.0:
        a = A
        b = B
        c = C
        if (A[0] < 0.0) == (B[0] < 0.0):
            a = C
            c = A
        elif (A[0] < 0.0) == (C[0] < 0.0):
            a = B
            b = A
        t = a[0] / (a[0] - b[0])
        s = a[0] / (a[0] - c[0])
        frac = t * s * sublevel(a[1], a[1] + t * (b[1] - a[1]), a[1] + s * (c[1] - a[1]))
        both = wp.where(a[0] < 0.0, frac, down - frac)
        both = wp.clamp(both, wp.max(0.0, left + down - 1.0), wp.min(left, down))
    return wp.vec4(both, down - both, left - both, wp.max(0.0, 1.0 - left - down + both))


@wp.func
def to_chart(r: wp.vec3, b: wp.vec3, c: wp.vec3, db: wp.vec3, dc: wp.vec3, inv_det: float):
    # Local affine pullback of a tangent vector, using the same pad face
    # as the contact law. db and dc are the two deformed edges.
    y = (r[0] * dc[1] - r[1] * dc[0]) * inv_det
    z = (r[1] * db[0] - r[0] * db[1]) * inv_det
    return wp.vec2(y * b[0] + z * c[0], y * b[1] + z * c[1])
