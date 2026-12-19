"""XHAND1 12-joint 5-finger hand: FK/IK pinch & wrap kinematics and CAD-SDF pads."""

from functools import lru_cache
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .op3 import ASSETS, ROOT
from ..deformable.protocol import poses as bench_poses

DIR = ASSETS / "xhand1"
MU = 1.0
PITCH = 0.0025
REV = "xhand1-120-r2"
# opening_mm, gap_mm, pad_center_mm, descent_mm
GRASPS = {
    "foam": (34.0, 17.0, [0.0, 0.0, 16.5], 33.0),
    "rubber_duck_toy": (48.0, 8.0, [5.0, 0.0, 41.0], 30.0),
}

# Pinch order: pad 0 = index (global 120..239), pad 1 = thumb (global 0..119)
PINCH_FINGERS = (1, 0)
PINCH_JOINTS = [
    "right_hand_thumb_bend_joint",
    "right_hand_thumb_rota_joint1",
    "right_hand_thumb_rota_joint2",
    "right_hand_index_bend_joint",
    "right_hand_index_joint1",
    "right_hand_index_joint2",
]
IDLE_FINGERS_Q = {
    "right_hand_mid_joint1": 0.15,
    "right_hand_mid_joint2": 0.15,
    "right_hand_ring_joint1": 0.15,
    "right_hand_ring_joint2": 0.15,
    "right_hand_pinky_joint1": 0.15,
    "right_hand_pinky_joint2": 0.15,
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
def _xml_tree():
    root = ET.parse(DIR / "xhand_right.xml").getroot()
    comp = root.find("compiler")
    angle_deg = (comp.get("angle", "degree") if comp is not None else "degree") == "degree"
    euler_seq = (comp.get("eulerseq", "xyz") if comp is not None else "xyz").upper()
    nodes = []
    joint_order = []
    bounds = {}

    def walk(el, parent):
        name = el.get("name")
        pos = np.fromstring(el.get("pos", "0 0 0"), sep=" ")
        if el.get("quat"):
            q = np.fromstring(el.get("quat"), sep=" ")
            R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        elif el.get("euler"):
            e = np.fromstring(el.get("euler"), sep=" ")
            R = Rotation.from_euler(euler_seq, e, degrees=angle_deg).as_matrix()
        else:
            R = np.eye(3)
        j = el.find("joint")
        jinfo = None
        if j is not None:
            jn = j.get("name")
            ax = _unit(np.fromstring(j.get("axis", "0 0 1"), sep=" "))
            rng = np.fromstring(j.get("range", "-3.14 3.14"), sep=" ")
            jinfo = (jn, ax, rng)
            joint_order.append(jn)
            bounds[jn] = rng
        nodes.append((name, parent, pos, R, jinfo))
        for child in el.findall("body"):
            walk(child, name)

    for b in root.find("worldbody").findall("body"):
        walk(b, None)
    return nodes, joint_order, bounds


@lru_cache(None)
def _raw_sites():
    xl = np.load(DIR / "xhand1_layout_600.npz", allow_pickle=True)
    fingers = [str(f) for f in xl["fingers"]]
    bodies = [str(b) for b in xl["distal_body_names"]]
    pts_all = []
    axes_all = []
    uv_all = []
    for fi in range(5):
        p = xl["site_local_3d_m"][fi].reshape(10, 12, 3).astype(np.float64)
        vv, uu = np.gradient(p, axis=(0, 1))
        n = np.cross(uu, vv)
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        if np.sum((p - p.mean((0, 1))) * n) < 0:
            n = -n
        u = uu / np.linalg.norm(uu, axis=2, keepdims=True)
        v = np.cross(n, u)
        v /= np.linalg.norm(v, axis=2, keepdims=True)
        u = np.cross(v, n)
        pts_all.append(p.reshape(120, 3))
        axes_all.append(np.stack([u, v, n], axis=2).reshape(120, 3, 3))  # rows = u, v, n
        uv_all.append(xl["layout_uv_m"][fi].astype(np.float64))
    return fingers, bodies, pts_all, axes_all, uv_all


def _chart_for(fi):
    _, bodies, pts_all, axes_all, _ = _raw_sites()
    p = pts_all[fi].reshape(10, 12, 3)
    n = axes_all[fi][:, 2].reshape(10, 12, 3)
    sub_p = p[2:8, 2:10].reshape(-1, 3)
    sub_n = n[2:8, 2:10].reshape(-1, 3)
    nz = _unit(sub_n.mean(0))
    proj = sub_p @ nz
    top = proj >= np.percentile(proj, 85)
    origin = sub_p[top].mean(0)
    origin = origin + (proj.max() - origin @ nz) * nz
    ref = np.array([1.0, 0.0, 0.0]) if abs(nz[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    vy = _unit(np.cross(nz, ref))
    ux = np.cross(vy, nz)
    return bodies[fi], _tf(np.stack([ux, vy, nz], axis=1), origin)


@lru_cache(None)
def mounts():
    return [_chart_for(fi) for fi in PINCH_FINGERS]


def fk(q):
    """Forward kinematics for all XHAND1 links from 12-vector or dict of joint angles."""
    nodes, joint_order, bounds = _xml_tree()
    qmap = dict(zip(joint_order, q)) if not isinstance(q, dict) else q
    T = {}
    for name, parent, pos, R, jinfo in nodes:
        Tp = np.eye(4) if parent is None else T[parent]
        Tloc = _tf(R, pos)
        if jinfo is not None:
            jn, ax, rng = jinfo
            ang = float(qmap.get(jn, 0.0))
            assert rng[0] - 1e-5 <= ang <= rng[1] + 1e-5, (jn, ang, rng)
            Tloc = Tloc @ _tf(Rotation.from_rotvec(ax * ang).as_matrix(), np.zeros(3))
        T[name] = Tp @ Tloc
    return T


def layout(rigid=False):
    """Return (centers, axes, pad_index, global_ids) in pad chart frame (pinch) or body frame (rigid)."""
    _, _, pts_all, axes_all, _ = _raw_sites()
    if rigid:
        centers = np.concatenate(pts_all, axis=0)
        axes = np.concatenate(axes_all, axis=0)
        pad = np.repeat(np.arange(5), 120)
        gids = np.arange(600)
        return centers, axes, pad, gids
    ms = mounts()
    c_list, a_list, p_list, g_list = [], [], [], []
    for pad_i, (fi, (_, T_m)) in enumerate(zip(PINCH_FINGERS, ms)):
        R_m = T_m[:3, :3]
        t_m = T_m[:3, 3]
        c_list.append((pts_all[fi] - t_m) @ R_m)
        a_list.append(axes_all[fi] @ R_m)
        p_list.append(np.full(120, pad_i, dtype=int))
        g_list.append(np.arange(fi * 120, (fi + 1) * 120, dtype=int))
    return (
        np.concatenate(c_list, axis=0),
        np.concatenate(a_list, axis=0),
        np.concatenate(p_list, axis=0),
        np.concatenate(g_list, axis=0),
    )


def display_uv(rigid=False):
    _, _, _, _, uv_all = _raw_sites()
    if rigid:
        return uv_all
    return [uv_all[fi] for fi in PINCH_FINGERS]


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
    _, _, bounds = _xml_tree()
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
    """Smooth continuation IK curve from closed gap g (mm) to open gap opening (mm)."""
    _, joint_order, _ = _xml_tree()
    cache = ROOT / "xhand1_pinch_ik_r2.npz"
    cached_q = None
    if cache.is_file():
        ck_data = np.load(cache)
        for key, (op, gp, _, _) in GRASPS.items():
            ck = "foam_q" if key == "foam" else "duck_q"
            if np.isclose(g, gp) and np.isclose(opening, op) and ck in ck_data:
                cached_q = ck_data[ck].astype(np.float64)
                break
    frames = []
    if cached_q is not None:
        for q12 in cached_q:
            T = fk(q12)
            l, r = [T[b] @ M for b, M in mounts()]
            W, c = _orientation(l, r)
            frames.append(
                (
                    np.linalg.norm(r[:3, 3] - l[:3, 3]),
                    q12,
                    W,
                    c,
                    np.stack([W @ l[:3, :3], W @ r[:3, :3]]).transpose(0, 2, 1),
                )
            )
    else:
        seed = np.array([1.19, 0.86, 0.02, -0.174, 1.18, 0.34])
        grid_mm = np.linspace(g, opening, 61)
        q_cur = _solve_pinch(grid_mm[0], seed)
        for dm in grid_mm:
            q_cur = _solve_pinch(dm, q_cur)
            l, r = _pads(q_cur)
            W, c = _orientation(l, r)
            qm = _pinch_qmap(q_cur)
            q12 = np.array([qm.get(jn, 0.0) for jn in joint_order])
            frames.append(
                (
                    np.linalg.norm(r[:3, 3] - l[:3, 3]),
                    q12,
                    W,
                    c,
                    np.stack([W @ l[:3, :3], W @ r[:3, :3]]).transpose(0, 2, 1),
                )
            )
    d, j, w, c, b = map(np.array, zip(*frames))
    assert np.all(np.diff(d) > 0.0), "Non-monotonic XHAND1 pinch path"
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
    """Build 3D CAD-SDF cache for index (pad 0) and thumb (pad 1) fingertips."""
    from .surface_contact import build_sdf_cache, _compute_sdf_points

    _, bodies, pts_all, axes_all, _ = _raw_sites()
    ms = mounts()
    stls = {
        0: "right_hand_thumb_rota_link2.STL",
        1: "right_hand_index_rota_link2.STL",
    }
    specs = []
    for pad_i, (fi, (_, T_m)) in enumerate(zip(PINCH_FINGERS, ms)):
        stl_path = str(DIR / "assets/right" / stls[fi])
        try:
            import open3d as o3d

            mesh = o3d.io.read_triangle_mesh(stl_path)
            v_raw = np.asarray(mesh.vertices, dtype=np.float64)
            F = np.asarray(mesh.triangles, dtype=np.int32)
        except ImportError:
            import trimesh

            mesh = trimesh.load(stl_path, force="mesh")
            v_raw = np.asarray(mesh.vertices, dtype=np.float64)
            F = np.asarray(mesh.faces, dtype=np.int32)
        R_m = T_m[:3, :3]
        t_m = T_m[:3, 3]
        V = (v_raw - t_m) @ R_m
        sp = (pts_all[fi] - t_m) @ R_m
        ax = axes_all[fi] @ R_m
        sd0 = _compute_sdf_points(V, F, sp)
        off = float(np.median(sd0))
        specs.append(
            dict(
                V=V,
                F=F,
                site_p=sp,
                site_u=ax[:, 0],
                site_v=ax[:, 1],
                site_n=ax[:, 2],
                surface_offset=off,
                r_sense=0.0022,
                min_normal_dot=0.25,
            )
        )
    build_sdf_cache(ROOT / "xhand1_sdf.npz", specs, step=0.00045, pad_margin=0.003, front_margin=0.0025)


def surface_spec():
    return dict(
        sdf_path=ROOT / "xhand1_sdf.npz",
        r_cap=0.00058,
        sub_caps=4,
        mu=MU,
        tip=REV,
        active_channels=[120, 120],
        global_ids=np.r_[120:240, 0:120],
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
