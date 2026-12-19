"""Tesollo DG-5F + ADI DEX-01 (20 joints, 740 taxels/tip): pure-NumPy FK/IK and CAD-SDF."""

from functools import lru_cache
import json
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .op3 import ASSETS, ROOT
from ..deformable.protocol import poses as bench_poses

DIR = ASSETS / "tesollo_dex01"
MU = 1.0
PITCH = 0.000879
REV = "tesollo-dex01-740-r1"
# opening_mm, gap_mm, pad_center_mm, descent_mm
GRASPS = {
    "foam": (34.0, 17.5, [0.0, 0.0, 17.0], 33.0),
    "rubber_duck_toy": (48.0, 8.5, [5.0, 0.0, 41.0], 30.0),
}

# Pinch pads: pad 0 = index (rl_dg_2_sensor, global 740..1479), pad 1 = thumb (rl_dg_1_sensor, global 0..739)
PINCH_FINGERS = (1, 0)  # 0-based indices into dg_1..dg_5
SENSOR_BODIES = [f"rl_dg_{k}_sensor" for k in range(1, 6)]
DRIVE_NAMES = [f"rj_dg_{k}_{j}" for k in range(1, 6) for j in range(1, 5)]
PINCH_JOINTS = [f"rj_dg_1_{j}" for j in range(1, 5)] + [f"rj_dg_2_{j}" for j in range(1, 5)]
IDLE_FINGERS_Q = {
    "rj_dg_3_1": 0.0,
    "rj_dg_3_2": 0.15,
    "rj_dg_3_3": 0.15,
    "rj_dg_3_4": 0.10,
    "rj_dg_4_1": 0.0,
    "rj_dg_4_2": 0.15,
    "rj_dg_4_3": 0.15,
    "rj_dg_4_4": 0.10,
    "rj_dg_5_1": 0.0,
    "rj_dg_5_2": 0.15,
    "rj_dg_5_3": 0.15,
    "rj_dg_5_4": 0.10,
}
W_CYL = Rotation.from_euler("x", 90, degrees=True).as_matrix()


def _unit(x):
    return x / np.linalg.norm(x)


def _tf(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


@lru_cache(None)
def _kinematics():
    tk = np.load(ROOT / "tesollo_kinematics.npz", allow_pickle=True)
    raw_joints = json.loads(str(tk["joints_json"]))
    # Topological sort once from rl_dg_mount
    seen = {"rl_dg_mount"}
    ordered = []
    rem = list(raw_joints)
    while rem:
        nxt = []
        for j in rem:
            if j["parent"] in seen:
                T0 = _tf(Rotation.from_quat(j["q0"]).as_matrix(), j["p0"])
                T1_inv = np.linalg.inv(_tf(Rotation.from_quat(j["q1"]).as_matrix(), j["p1"]))
                ordered.append(
                    (
                        j["name"],
                        j["type"],
                        j["parent"],
                        j["child"],
                        T0,
                        T1_inv,
                        j["axis"],
                        np.deg2rad([j["lower_deg"], j["upper_deg"]]),
                    )
                )
                seen.add(j["child"])
            else:
                nxt.append(j)
        rem = nxt
    bounds = {j[0]: j[7] for j in ordered if j[1] == "revolute"}
    return ordered, bounds, tk["sensor_v"].astype(np.float64), tk["sensor_f"].astype(np.int32)


@lru_cache(None)
def _raw_sites():
    tl = np.load(DIR / "dex01_layout_740.npz")
    pts = tl["local_pos_m"].astype(np.float64)
    # site_basis.npy has shape (740, 3, 3) with columns (u, v, n) -> transpose to rows!
    basis = np.load(DIR / "site_basis.npy").astype(np.float64)
    # Verify column 2 matches local_normal!
    nrm = tl["local_normal"].astype(np.float64)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    if float(np.mean((basis[:, :, 2] * nrm).sum(1))) > 0.99:
        axes = basis.transpose(0, 2, 1)
    else:
        axes = basis
    # Ensure exact right-handed orthonormal rows (u, v, n)
    n = axes[:, 2]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    v = np.cross(n, axes[:, 0])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    u = np.cross(v, n)
    axes = np.stack([u, v, n], axis=1)
    uv = tl["layout_uv"].astype(np.float64)
    return pts, axes, uv


@lru_cache(None)
def _sensor_chart():
    pts, axes, _ = _raw_sites()
    nz = _unit(axes[:, 2].mean(0))
    proj = pts @ nz
    top = proj >= np.percentile(proj, 85)
    origin = pts[top].mean(0)
    origin = origin + (proj.max() - origin @ nz) * nz
    ref = np.array([1.0, 0.0, 0.0]) if abs(nz[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    vy = _unit(np.cross(nz, ref))
    ux = np.cross(vy, nz)
    return _tf(np.stack([ux, vy, nz], axis=1), origin)


@lru_cache(None)
def mounts():
    M = _sensor_chart()
    return [(SENSOR_BODIES[fi], M) for fi in PINCH_FINGERS]


def fk(q):
    """Pure-NumPy forward kinematics for all Tesollo DG-5F bodies (0.13 um vs USD)."""
    ordered, _, _, _ = _kinematics()
    qmap = dict(zip(DRIVE_NAMES, q)) if not isinstance(q, dict) else q
    T = {"rl_dg_mount": np.eye(4)}
    for name, jtype, parent, child, T0, T1_inv, axis, rng in ordered:
        if jtype == "revolute":
            ang = float(qmap.get(name, 0.0))
            assert rng[0] - 1e-4 <= ang <= rng[1] + 1e-4, (name, ang, rng)
            R = _tf(Rotation.from_euler(axis, ang).as_matrix(), np.zeros(3))
            T[child] = T[parent] @ T0 @ R @ T1_inv
        else:
            T[child] = T[parent] @ T0 @ T1_inv
    return T


def layout(rigid=False):
    """Return (centers, axes, pad_index, global_ids)."""
    pts, axes, _ = _raw_sites()
    if rigid:
        return (
            np.tile(pts, (5, 1)),
            np.tile(axes, (5, 1, 1)),
            np.repeat(np.arange(5), 740),
            np.arange(5 * 740),
        )
    M = _sensor_chart()
    R_m = M[:3, :3]
    t_m = M[:3, 3]
    p_local = (pts - t_m) @ R_m
    a_local = axes @ R_m
    gids = np.concatenate([np.arange(fi * 740, (fi + 1) * 740) for fi in PINCH_FINGERS])
    return (
        np.tile(p_local, (2, 1)),
        np.tile(a_local, (2, 1, 1)),
        np.repeat([0, 1], 740),
        gids,
    )


def display_uv():
    return _raw_sites()[2]


def _pinch_qmap(a):
    qm = dict(IDLE_FINGERS_Q)
    qm.update(zip(PINCH_JOINTS, a))
    return qm


def _pads(a):
    T = fk(_pinch_qmap(a))
    return [T[b] @ M for b, M in mounts()]


def _orientation(l, r):
    c = 0.5 * (l[:3, 3] + r[:3, 3])
    e = _unit(r[:3, 3] - l[:3, 3])
    x = _unit(np.cross(e, -c))
    return np.stack([x, e, np.cross(x, e)]), c


def _solve_pinch(gap_mm, seed):
    _, bounds, _, _ = _kinematics()
    bnds = np.array([bounds[n] for n in PINCH_JOINTS]).T
    s = np.clip(np.asarray(seed, float), bnds[0] + 1e-4, bnds[1] - 1e-4)

    def res(a):
        l, r = _pads(a)
        d = r[:3, 3] - l[:3, 3]
        e = _unit(d)
        return np.r_[
            4000.0 * (np.linalg.norm(d) - gap_mm * 0.001),
            l[:3, 2] - e,
            r[:3, 2] + e,
            0.04 * (a - s),
        ]

    return least_squares(res, s, bounds=bnds).x


@lru_cache(None)
def path(g, opening):
    tk = np.load(ROOT / "tesollo_kinematics.npz", allow_pickle=True)
    cached_q = None
    for key, (op, gp, _, _) in GRASPS.items():
        ck = "pinch_foam_q" if key == "foam" else "pinch_duck_q"
        if np.isclose(g, gp) and np.isclose(opening, op) and ck in tk:
            cached_q = tk[ck].astype(np.float64)
            break
    frames = []
    if cached_q is not None:
        for q20 in cached_q:
            T = fk(q20)
            l, r = [T[b] @ M for b, M in mounts()]
            W, c = _orientation(l, r)
            frames.append(
                (
                    np.linalg.norm(r[:3, 3] - l[:3, 3]),
                    q20,
                    W,
                    c,
                    np.stack([W @ l[:3, :3], W @ r[:3, :3]]).transpose(0, 2, 1),
                )
            )
    else:
        seed = np.array([-0.31, -1.68, 1.56, -1.27, -0.31, 0.50, 1.43, -0.10])
        grid_mm = np.linspace(g, opening, 61)
        q_cur = _solve_pinch(grid_mm[0], seed)
        for dm in grid_mm:
            q_cur = _solve_pinch(dm, q_cur)
            l, r = _pads(q_cur)
            W, c = _orientation(l, r)
            qm = _pinch_qmap(q_cur)
            q20 = np.array([qm.get(jn, 0.0) for jn in DRIVE_NAMES])
            frames.append(
                (
                    np.linalg.norm(r[:3, 3] - l[:3, 3]),
                    q20,
                    W,
                    c,
                    np.stack([W @ l[:3, :3], W @ r[:3, :3]]).transpose(0, 2, 1),
                )
            )
    d, j, w, c, b = map(np.array, zip(*frames))
    assert np.all(np.diff(d) > 0.0), "Non-monotonic Tesollo pinch path"
    return d, j, w, c, b


def _orthonormalize(R):
    n = R[..., 2, :]
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    v = np.cross(n, R[..., 0, :])
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    u = np.cross(v, n)
    out = np.empty_like(R)
    out[..., 0, :] = u
    out[..., 1, :] = v
    out[..., 2, :] = n
    return out


def poses(*a):
    p, _ = bench_poses(*a)
    gap = p[:, 1, 1] - p[:, 0, 1]
    d, j, w, c, b = path(a[3], a[6])
    R = np.stack([np.interp(gap, d, x) for x in b.reshape(len(d), -1).T], 1).reshape(len(p), 2, 3, 3)
    return p, _orthonormalize(R)


def build():
    """Build 3D CAD-SDF cache for DEX-01 index & thumb fingertips (identical CAD)."""
    from .surface_contact import build_sdf_cache

    _, _, V_raw, F_raw = _kinematics()
    pts, axes, _ = _raw_sites()
    M = _sensor_chart()
    R_m = M[:3, :3]
    t_m = M[:3, 3]
    V = (V_raw - t_m) @ R_m
    sp = (pts - t_m) @ R_m
    ax = axes @ R_m
    spec = dict(
        V=V,
        F=F_raw,
        site_p=sp,
        site_u=ax[:, 0],
        site_v=ax[:, 1],
        site_n=ax[:, 2],
        surface_offset=0.0,
        r_sense=0.0012,
        min_normal_dot=0.25,
    )
    build_sdf_cache(
        ROOT / "tesollo_sdf.npz", [spec, spec], step=0.0004, pad_margin=0.003, front_margin=0.0025
    )


def surface_spec():
    return dict(
        sdf_path=ROOT / "tesollo_sdf.npz",
        r_cap=0.000422,
        sub_caps=1,
        mu=MU,
        tip=REV,
        active_channels=[740, 740],
        global_ids=np.r_[740:1480, 0:740],
    )


def configure(opts):
    opening, gap, center, restore = GRASPS[opts["shape"]]
    duck = opts["shape"] == "rubber_duck_toy"
    if opts["method"] == "hydro":
        opts.update(sub=4000 if duck else 2000, sweeps=20)
    opts.update(
        opening=opening,
        gap=gap,
        center=center,
        restore=restore,
        mount_poses=poses,
        cap=750000 if opts["method"] == "hydro" else 240000,
        cad_rim=False,
    )


if __name__ == "__main__":
    build()
