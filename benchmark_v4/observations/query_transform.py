"""Cached double-precision coordinate transforms; no changes to SDF law."""
import warp as wp
wp.set_module_options({'fuse_fp': False})

@wp.kernel
def to_local(points: wp.array(dtype=wp.vec3d), centers: wp.array(dtype=wp.vec3d), rotations: wp.array(dtype=wp.mat33d), n: int, local: wp.array(dtype=wp.vec3), directions: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    w = i // n
    p = points[i % n] - centers[w]
    r = rotations[w]
    v = wp.vec3d(p[0] * r[0, 0] + p[1] * r[1, 0] + p[2] * r[2, 0], p[0] * r[0, 1] + p[1] * r[1, 1] + p[2] * r[2, 1], p[0] * r[0, 2] + p[1] * r[1, 2] + p[2] * r[2, 2])
    local[i] = wp.vec3(wp.float32(v[0]), wp.float32(v[1]), wp.float32(v[2]))
    if i % n == 0:
        directions[w] = wp.vec3(wp.float32(r[2, 0]), wp.float32(r[2, 1]), wp.float32(r[2, 2]))

@wp.kernel
def to_world(centers: wp.array(dtype=wp.vec3d), rotations: wp.array(dtype=wp.mat33d), n: int, distance: wp.array(dtype=float), depth: wp.array(dtype=float), normal: wp.array(dtype=wp.vec3), closest: wp.array(dtype=wp.vec3), valid: wp.array(dtype=int), packed: wp.array2d(dtype=wp.float64)):
    i = wp.tid()
    w = i // n
    r = rotations[w]
    a = normal[i]
    b = closest[i]
    packed[i, 0] = wp.float64(distance[i])
    packed[i, 1] = wp.float64(depth[i])
    for j in range(3):
        packed[i, 2 + j] = wp.float64(a[0]) * r[j, 0] + wp.float64(a[1]) * r[j, 1] + wp.float64(a[2]) * r[j, 2]
        packed[i, 5 + j] = wp.float64(b[0]) * r[j, 0] + wp.float64(b[1]) * r[j, 1] + wp.float64(b[2]) * r[j, 2] + centers[w][j]
    packed[i, 8] = wp.float64(valid[i])
