import warp as wp


@wp.func
def grid_interp(field: wp.array3d(dtype=wp.vec4), p: wp.vec3):
    i = wp.int32(wp.floor(p[0]))
    j = wp.int32(wp.floor(p[1]))
    k = wp.int32(wp.floor(p[2]))
    a = p[0] - float(i)
    b = p[1] - float(j)
    c = p[2] - float(k)
    val = wp.vec4(0.0)
    for h in range(2):
        for l in range(2):
            for m in range(2):
                w = (
                    wp.where(h == 0, 1.0 - a, a)
                    * wp.where(l == 0, 1.0 - b, b)
                    * wp.where(m == 0, 1.0 - c, c)
                )
                val += field[i + h, j + l, k + m] * w
    return val
