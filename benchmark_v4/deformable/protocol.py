"""Prescribed finger bases only. No object positions or velocities are commanded."""

import numpy as np


def ramp(t, a, b):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * x * (10 + x * (6 * x - 15))


# Finger coordinates are chosen for the geometry, independently of contact method.
# X centre, Y centre, height and final face separation, in mm.
GRIPS = {"foam": (0.0, 0.0, 19.5, 20.8), "rubber_duck_toy": (-4.0, 0.0, 22.0, 44.0)}


def poses(shape, bench, time, gap=None, toe=0.0, center=None, opening=None, restore=None, retreat=0.0):
    """Optional retreat in mm per finger starts only after the nominal opening."""
    if not np.isfinite(retreat) or retreat < 0.0 or (bench and retreat != 0.0):
        raise ValueError("Additional release travel must be nonnegative and requires two fingers")
    a = lambda lo, hi: ramp(time, lo, hi)
    o = np.zeros((len(time), 2, 3))
    R = np.zeros((len(time), 2, 3, 3))
    if bench:
        # single run, three separated indentations, press/drag, pure twist, unloading,
        # followed by an oblique approach and repeat.
        depth = 0.0012 * a(0.04, 0.18) + 0.0015 * a(0.285, 0.425) - 0.0027 * a(1.19, 1.31)
        depth += 0.0027 * (a(1.44, 1.58) - a(1.71, 1.85))
        depth += 0.0027 * (a(2.00, 2.14) - a(2.27, 2.41))
        o[:, 0, 2] = 0.02055 - depth
        o[:, 0, 0] = 0.0025 * (a(0.51, 0.59) - 2 * a(0.615, 0.755) + a(0.78, 0.86))
        angle = 0.52 * (a(0.87, 1.005) - a(1.035, 1.17))
        tilt = 0.092 * (a(1.33, 1.42) - a(1.86, 1.94))
        u, v = np.cos(angle), np.sin(angle)
        c, s = np.cos(tilt), np.sin(tilt)
        R[:, 0, 0] = np.c_[u * c, v, -u * s]
        R[:, 0, 1] = np.c_[v * c, -u, -v * s]
        R[:, 0, 2] = np.c_[-s, np.zeros_like(s), -c]
    else:
        x, y, z, d = GRIPS[shape]
        if center is not None:
            x, y, z = center
        if gap is not None:
            d = gap
        open_gap = {"foam": 34.0, "rubber_duck_toy": 65.0}[shape]
        if opening is not None:
            open_gap = opening
        aperture = open_gap + (d - open_gap) * (a(0.145, 0.435) - a(1.81, 2.035))
        if retreat:
            aperture += 2 * retreat * a(2.035, 2.115)
        x = x + 28 * a(0.985, 1.305)
        # Leave some vertical finger travel unused for hollow parts that sag
        # underneath the grasp. Release after support rather than re-crushing them.
        if restore is None:
            restore = 26.5 if shape == "rubber_duck_toy" else 34.0
        z = z + 34 * a(0.535, 0.865) - restore * a(1.43, 1.76)
        for j, sign in enumerate([1.0, -1.0]):
            ang = np.deg2rad(toe)
            c, s = np.cos(ang), np.sin(ang)
            R[:, j] = [[-sign, 0, 0], [0, -sign * s, c], [0, sign * c, s]]
            o[:, j, 0] = x
            o[:, j, 1] = y - sign * aperture / 2
            o[:, j, 2] = z
        o *= 0.001
    return o, R
