"""Rest-relative tetrahedral law with additional volumetric resistance for J < 0.6.

This variant for larger free objects has the same response as material_precision
down to J=0.6. A repulsive dW/dJ term below it opposes local collapse.
It never clips position, displacement or actual J. Nonpositive J fails the run.
"""

import numpy as np
import warp as wp


@wp.kernel
def elastic(
    q: wp.array[wp.vec3d],
    rest: wp.array[wp.vec3d],
    ids: wp.array2d[int],
    inv: wp.array[wp.mat33d],
    volume: wp.array[wp.float64],
    mu: wp.float64,
    lam: wp.float64,
    gain: wp.float64,
    bad: wp.array(dtype=int),
    out: wp.array[wp.vec3],
):
    n = wp.tid()
    i = ids[n, 0]
    j = ids[n, 1]
    k = ids[n, 2]
    l = ids[n, 3]
    u = q[i] - rest[i]
    du = wp.matrix_from_cols(q[j] - rest[j] - u, q[k] - rest[k] - u, q[l] - rest[l] - u)
    I = wp.identity(n=3, dtype=wp.float64)
    G = du * inv[n]
    F = I + G
    x = wp.vec3d(F[0, 0], F[1, 0], F[2, 0])
    y = wp.vec3d(F[0, 1], F[1, 1], F[2, 1])
    z = wp.vec3d(F[0, 2], F[1, 2], F[2, 2])
    cof = wp.matrix_from_cols(wp.cross(y, z), wp.cross(z, x), wp.cross(x, y))
    dev = mu * (wp.float64(1.0) - wp.float64(1.0) / (wp.ddot(F, F) + wp.float64(1.0)))
    vol = lam * (wp.determinant(F) - wp.float64(1.0)) - mu * wp.float64(0.75)
    compression = wp.max(
        wp.float64(0.60) / wp.max(wp.determinant(F), wp.float64(0.10)) - wp.float64(1.0), wp.float64(0.0)
    )
    vol -= gain * mu * compression * compression
    if wp.determinant(F) <= wp.float64(0.0) or not wp.isfinite(wp.determinant(F)):
        wp.atomic_add(bad, 5, 1)
    P = G * dev + (cof - I) * vol + I * (dev + vol)
    H = P * wp.transpose(inv[n]) * volume[n]
    a = wp.vec3(wp.vec3d(H[0, 0], H[1, 0], H[2, 0]))
    b = wp.vec3(wp.vec3d(H[0, 1], H[1, 1], H[2, 1]))
    c = wp.vec3(wp.vec3d(H[0, 2], H[1, 2], H[2, 2]))
    wp.atomic_add(out, i, a + b + c)
    wp.atomic_sub(out, j, a)
    wp.atomic_sub(out, k, b)
    wp.atomic_sub(out, l, c)


def configure(model, rest, precise, young, poisson, gain, bad):
    import newton._src.solvers.semi_implicit.solver_semi_implicit as impl

    original = impl.eval_tetrahedra_forces
    t = model.tet_indices.numpy()
    x = rest.astype(float)
    D = (x[t[:, 1:]] - x[t[:, :1]]).transpose(0, 2, 1)
    vol = np.linalg.det(D) / 6
    assert np.min(vol) > 0 and np.all(model.tet_materials.numpy()[:, 2] == 0)
    args = [
        precise,
        wp.array(x, dtype=wp.vec3d),
        model.tet_indices,
        wp.array(np.linalg.inv(D), dtype=wp.mat33d),
        wp.array(vol, dtype=wp.float64),
        wp.float64(young / (2 * (1 + poisson))),
        wp.float64(young * poisson / ((1 + poisson) * (1 - 2 * poisson))),
        wp.float64(gain),
        bad,
    ]

    def dispatch(current, state, control, out):
        if current is not model:
            return original(current, state, control, out)
        wp.launch(elastic, len(t), [*args, out], device=model.device)

    return dispatch
