"""Isolated pad checks, independent of the demonstration trajectories."""

import argparse
import numpy as np
import warp as wp
from .pad_contact import Pad, surface_contact
from .geometry import ROOT, sensor_definition
from .footprint import quadrants


@wp.kernel
def fractions(tri: wp.array2d(dtype=wp.vec2), out: wp.array(dtype=wp.vec4)):
    i = wp.tid()
    out[i] = quadrants(tri[i, 0], tri[i, 1], tri[i, 2])


def check_clip():
    """Reference clipping works in barycentric space even for thin triangles."""
    data = np.random.default_rng(42).uniform(-1.0, 1.0, (1000, 3, 2)).astype("f")
    data[:100, 0, 0] = 0.0
    data[:50, 0, 1] = 0.0
    ref = []
    for tri in data.astype(float):
        shares = []
        for side in range(4):
            poly = list(np.eye(3))
            for axis in (0, 1):
                normal = tri[:, axis] * (1 if side & (1 << axis) else -1)
                clipped = []
                for j, q in enumerate(poly):
                    p = poly[j - 1]
                    a, b = p @ normal, q @ normal
                    if (a >= 0) != (b >= 0):
                        clipped.append(p + (q - p) * a / (a - b))
                    if b >= 0:
                        clipped.append(q)
                poly = clipped
            shares.append(
                abs(sum(p[0] * poly[j - 1][1] - p[1] * poly[j - 1][0] for j, p in enumerate(poly)))
            )
        ref.append(shares)
    out = wp.zeros(len(data), dtype=wp.vec4)
    wp.launch(fractions, len(data), [wp.array(data, dtype=wp.vec2), out])
    areas = out.numpy()
    np.testing.assert_allclose(areas.sum(1), 1.0, atol=3e-7)
    assert areas.min() >= 0.0
    np.testing.assert_allclose(areas, ref, atol=1.0e-6)
    print("footprint maximum absolute error", np.abs(areas - ref).max())


def check(fem, area=False):
    p = Pad(1, 1.25e-6, fem, 1.0e-6 if area else 0.0, area)
    offset = 0.0 if area else 0.0007
    body = wp.array(
        np.array([[-0.1, -0.1, -0.25], [-0.1, 0.2, -0.25], [0.2, -0.1, -0.25]]) * 0.001
        + [offset, offset, 0.0],
        dtype=wp.vec3,
    )
    v = wp.zeros_like(body)
    f = wp.zeros_like(v)
    vel = wp.array(np.ones((3, 3)) * [0.012, 0.0, 0.0], dtype=wp.vec3)
    ident = wp.array(np.tile(np.eye(3), (3, 1, 1)), dtype=wp.mat33)
    index = wp.zeros(1, dtype=int)
    err = wp.zeros(8, dtype=int)
    forces = wp.zeros(81, dtype=wp.vec3)
    xyz = np.array(sensor_definition()["layout"]["surface_xyz_m"])
    step = 1.25e-6
    args = [
        body,
        vel,
        f,
        wp.array([[0, 1, 2]], dtype=wp.vec3i),
        wp.array([[1 / 3] * 3], dtype=wp.vec3),
        wp.ones(1, dtype=float),
        ident,
        v,
        index,
        wp.zeros(1, dtype=wp.vec3),
        index,
        index,
        wp.ones(1, dtype=int),
        wp.zeros((2, 2, 2), dtype=wp.vec4),
        wp.vec3(0.0),
        0.000075,
        wp.array(xyz[:, 2], dtype=float),
        forces,
        wp.zeros(81, dtype=float),
        wp.zeros(1, dtype=wp.vec3),
        err,
        step,
        1.0,
        p.state,
        int(fem),
    ]
    wp.launch(surface_contact, 1, args)
    reaction = forces.numpy()
    assert reaction[44, 2] < 0 and reaction[44, 0] > 0
    np.testing.assert_allclose(f.numpy().sum(0), -reaction.sum(0), atol=2e-8)
    if fem:
        p.integrate(step, 1.0, err)
        p.record(reaction.sum(0)[None])
        assert np.min(p.state.x.numpy()[:, 2]) < 0.0
        if area:
            point = p.saved["centroid_uvn_N"][0][0]
            assert np.count_nonzero(point[:, 2]) == 1
            np.testing.assert_array_equal(np.flatnonzero(reaction[:, 2]), [35, 36, 43, 44])
            np.testing.assert_allclose(point.sum(0), reaction.sum(0), atol=2e-8)
            np.testing.assert_allclose(
                reaction[[35, 36, 43, 44], 2] / point[:, 2].sum(), np.array([2, 3, 3, 1]) / 9, atol=1e-6
            )
    assert not err.numpy().any()
    print("fem" if fem else "box", "unit reaction", reaction[44], flush=True)


def check_viscosity():
    """Compare the second unforced step after a load against the assembled matrices."""
    dt = 1.25e-6
    with np.load(ROOT / "pad_tet.npz") as data:
        rows = np.repeat(np.arange(len(data["mass"])), np.diff(data["ptr"]))
        col = data["cols"]
        blocks = data["blocks"]

    def apply(u):
        answer = np.zeros_like(u, dtype=float)
        np.add.at(answer, rows, np.einsum("ijk,ik->ij", blocks, u[col]))
        return answer

    reference = None
    for beta in (0.0, 1.0e-6):
        pad = Pad(1, dt, True, beta)
        err = wp.zeros(8, dtype=int)
        load = np.zeros((pad.count, 3), "f")
        load[-pad.fixed :] = np.random.default_rng(42).normal(size=(pad.fixed, 3)) * 1e-4
        wp.copy(pad.state.loads, wp.array(load, dtype=wp.vec3))
        pad.integrate(dt, 1.0, err)
        x = pad.state.x.numpy().astype(float)
        v = pad.state.vel.numpy().astype(float)
        if reference is None:
            reference = x.copy()
        else:
            np.testing.assert_array_equal(x, reference)
        np.testing.assert_allclose(pad.state.constitutive_x.numpy(), x + beta * v, atol=2e-14)
        viscous = -beta * apply(v)
        power = float((viscous * v).sum())
        assert power < 0 if beta else power == 0
        next_v = (v + dt * (viscous - apply(x)) / pad.mass[:, None]) / (1 + dt * 1600.0)
        next_v[: pad.fixed] = 0.0
        pad.integrate(dt, 1.0, err)
        actual = pad.state.vel.numpy()
        np.testing.assert_allclose(actual, next_v, atol=3e-9, rtol=3e-6)
        assert not err.numpy().any()
        print(
            "beta_s",
            beta,
            "viscous_power_W",
            power,
            "max_velocity_error_m_s",
            float(abs(next_v - actual).max()),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    wp.set_device(parser.parse_args().device)
    check(False)
    check(True)
    check_clip()
    check(True, True)
    check_viscosity()
