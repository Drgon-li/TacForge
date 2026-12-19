"""Mount trajectories from O10 USD joint frames, coupled distal joints and pad coordinates."""

import json, re
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from .op3 import ASSETS
from ..deformable.protocol import poses as bench_poses

HAND = ASSETS / "o10/omnihand_isaacsim/assets"


def frame(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def joints():
    usd = (HAND / "hand.usda").read_text()
    for name, s in re.findall(r'def PhysicsRevoluteJoint "([^"]+)"(.*?)\}', usd, re.S):

        def read(k):
            return re.search("physics:" + k + " = (.*)", s).group(1).strip()

        def local(i):
            def v(k):
                return np.fromstring(read("local" + k + i)[1:-1], sep=",")

            return frame(Rotation.from_quat(np.roll(v("Rot"), -1)).as_matrix(), v("Pos"))

        def link(i):
            return read("body" + i).split("/")[-1][:-1]

        yield name, link("0"), link("1"), local("0"), np.linalg.inv(local("1")), read("axis")[1].lower()


@lru_cache(maxsize=1)
def model():
    """Load external hand geometry only when a simulation needs it."""
    required = ("hand.usda", "hand.json", "joint_limits.json")
    missing = [name for name in required if not (HAND / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing O10 assets: " + ", ".join(missing)
            + ". Set TACTILE_ASSETS as described in ACTUATORS.md."
        )
    hand = json.loads((HAND / "hand.json").read_text())
    limits = json.loads((HAND / "joint_limits.json").read_text())
    names = ("thumb_roll", "thumb_abad", "thumb_mcp", "index_abad", "index_pip")
    surfaces = hand["surfaces"]
    return SimpleNamespace(
        joints=list(joints()), controls=hand["controls"], limits=limits,
        bounds=np.array([limits["R_" + n + "_joint"] for n in names]).T,
        surfaces=surfaces,
        mounts=[(s["parent"], chart(s, row)) for s, row in [(surfaces[0], 8), (surfaces[4], 7)]],
    )


def fk(a):
    hand = model()
    val = dict(zip(hand.controls["ACTIVE_ORDER"], a))
    val.update({n[2:-6]: val.get(key, 0.0) * k for n, (key, k) in hand.controls["COUPLED"].items()})
    T = {"palm": np.eye(4)}
    for n, p, c, l, r, x in hand.joints:
        angle = val.get(n[2:-6], 0.0)
        assert hand.limits[n][0] - 1e-6 <= angle <= hand.limits[n][1] + 1e-6
        T[c] = T[p] @ l @ frame(Rotation.from_euler(x, angle).as_matrix(), 0.0) @ r
    return T


def unit(x):
    return x / np.linalg.norm(x)


def chart(s, row):
    b = s["balls"]
    centers = np.array([x["position"] for x in b])
    normals = np.array([x["normal"] for x in b])
    F = centers + normals * 0.0006
    n = unit(normals[2 * row : 2 * row + 2].mean(0))
    u = unit(F[row * 2 + 1] - F[row * 2])
    v = unit(np.cross(n, u))
    return frame(np.stack([np.cross(v, n), v, n], axis=1), F[row * 2 : row * 2 + 2].mean(0))


def pads(a):
    T = fk(a)
    return [T[p] @ r for p, r in model().mounts]


def solve(g, a0=(0.15, -1.55, 0.65, -0.04, 1.0)):
    def residual(a):
        l, r = pads(a)
        d = r[:3, 3] - l[:3, 3]
        e = unit(d)
        return np.r_[5000 * (np.linalg.norm(d) - g * 0.001), l[:3, 2] - e, r[:3, 2] + e, (a - a0) * 0.02]

    return least_squares(residual, a0, bounds=model().bounds).x


def orientation(l, r):
    c = (l[:3, 3] + r[:3, 3]) / 2
    e = unit(r[:3, 3] - l[:3, 3])
    x = unit(np.cross(e, -c))
    return np.stack([x, e, np.cross(x, e)]), c


def planning(g, opening):
    a = solve(g)

    def distance(k):
        q = a.copy()
        q[[2, 4]] -= k * np.array([0.78, 1.0])
        l, r = pads(q)
        return np.linalg.norm(r[:3, 3] - l[:3, 3]) * 1e3

    from scipy.optimize import brentq

    delta = brentq(lambda k: distance(k) - opening, 0.0, 0.39)
    return a, delta


@lru_cache(None)
def path(g, opening):
    a, delta = planning(g, opening)
    frames = []
    for k in np.linspace(0, delta, 121):
        q = a.copy()
        q[[2, 4]] -= k * np.array([0.78, 1.0])
        l, r = pads(q)
        W, c = orientation(l, r)
        frames.append(
            (
                np.linalg.norm(r[:3, 3] - l[:3, 3]),
                q,
                W,
                c,
                np.stack([W @ l[:3, :3], W @ r[:3, :3]]).transpose(0, 2, 1),
            )
        )
    d, j, w, c, b = map(np.array, zip(*frames))
    assert np.all(np.diff(d) > 0.0)
    return d, j, w, c, b


def poses(*a):
    p, _ = bench_poses(*a)
    gap = p[:, 1, 1] - p[:, 0, 1]
    d, j, w, c, b = path(a[3], a[6])
    R = np.stack([np.interp(gap, d, x) for x in b.reshape(len(d), -1).T], 1).reshape(len(p), 2, 3, 3)
    # Interpolating two rotations shrinks the tangent basis. Restore a right-handed
    # orthonormal chart before every single substep, including approach and release.
    n = R[:, :, 2]
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    v = np.cross(n, R[:, :, 0])
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    R[:, :, 1] = v
    R[:, :, 0] = np.cross(v, n)
    return p, R


def configure(opts):
    duck = opts["shape"] == "rubber_duck_toy"
    if opts["method"] == "hydro" and not duck:
        opts.update(sub=2000, sweeps=20)
    opts.update(
        mount_poses=poses,
        center=[5.0, 0.0, 39.0] if duck else [0.0, 0.0, 16.0],
        gap=5.0 if duck else 17.0,
        opening=49.0 if duck else 32.0,
        restore=30.0 if duck else 33.0,
        cap=500000 if opts["method"] == "hydro" else 145000,
    )


def geometry():
    from scipy.interpolate import CubicHermiteSpline

    field = np.zeros((2, 801, 1, 4), "f")
    poles = np.zeros((2, 18, 3), "f")
    hand = model()
    for i, ((_, A), s) in enumerate(zip(hand.mounts, (hand.surfaces[0], hand.surfaces[4]))):
        b = s["balls"]
        n = np.array([v["normal"] for v in b])
        p = (np.array([v["position"] for v in b]) + n * 0.0006 - A[:3, 3]) @ A[:3, :3]
        poles[i, : len(p)] = p
        x, y, z = p.reshape(-1, 2, 3).mean(1).T
        nn = (n @ A[:3, :3]).reshape(-1, 2, 3).mean(1)
        h = CubicHermiteSpline(y, z + p[::2, 0] ** 2 / 0.026, -nn[:, 1] / nn[:, 2])
        Y = np.arange(801) * 0.000025 - 0.016
        field[i, :, 0, 0] = h(Y)
        field[i, :, 0, 1] = h(Y, 1)
    return field, poles
