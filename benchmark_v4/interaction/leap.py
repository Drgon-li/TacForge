"""LEAP Hand + XELA uSkin (16 joints, 18 pads / 368 taxels): FK/IK and CAD-SDF tips."""

from functools import lru_cache
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .op3 import ASSETS, ROOT
from ..deformable.protocol import poses as bench_poses

DIR = ASSETS / "leap_uskin"
MU = 1.0
REV = "leap-uskin-r1"
# opening_mm, gap_mm, pad_center_mm, descent_mm
GRASPS = {
    "foam": (36.0, 16.5, [0.0, 0.0, 21.5], 33.0),
    "rubber_duck_toy": (50.0, 8.0, [5.0, 0.0, 41.0], 30.0),
}

# Pinch pads: pad 0 = if_tip (pad_id=14, 30 ch), pad 1 = th_tip (pad_id=17, 30 ch)
PINCH_PADS = (14, 17)
PINCH_BODIES = ("if_ds", "th_ds")
PINCH_JOINTS = ["if_mcp", "if_rot", "if_pip", "if_dip", "th_cmc", "th_axl", "th_mcp", "th_ipl"]
IDLE_FINGERS_Q = {
    "mf_mcp": 0.15,
    "mf_rot": 0.0,
    "mf_pip": 0.15,
    "mf_dip": 0.15,
    "rf_mcp": 0.15,
    "rf_rot": 0.0,
    "rf_pip": 0.15,
    "rf_dip": 0.15,
}
# Rotate LEAP palm frame so finger spread (+X) maps to vertical cylinder axis (+Z_world).
W_CYL = Rotation.from_euler("y", -90, degrees=True).as_matrix()


def _unit(x):
    return x / np.linalg.norm(x)


def _tf(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


@lru_cache(None)
def _xml_tree():
    root = ET.parse(DIR / "leapXela_base_model.xml").getroot()
    defaults = {}

    def walk_def(el, inherited):
        cur = dict(inherited)
        j = el.find("joint")
        if j is not None:
            cur.update(j.attrib)
        cls = el.get("class")
        if cls:
            defaults[cls] = cur
        for c in el.findall("default"):
            walk_def(c, cur)

    for d in root.findall("default"):
        walk_def(d, {})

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
            R = Rotation.from_euler("xyz", np.fromstring(el.get("euler"), sep=" ")).as_matrix()
        else:
            R = np.eye(3)
        j = el.find("joint")
        jinfo = None
        if j is not None:
            attr = dict(defaults.get(j.get("class", ""), {}))
            attr.update(j.attrib)
            jn = attr.get("name")
            ax = _unit(np.fromstring(attr.get("axis", "0 0 1"), sep=" "))
            rng = np.fromstring(attr.get("range", "-3.14 3.14"), sep=" ")
            jpos = np.fromstring(attr.get("pos", "0 0 0"), sep=" ")
            jinfo = (jn, ax, rng, jpos)
            joint_order.append(jn)
            bounds[jn] = rng
        nodes.append((name, parent, pos, R, jinfo))
        for c in el.findall("body"):
            walk(c, name)

    for b in root.find("worldbody").findall("body"):
        walk(b, None)
    return nodes, joint_order, bounds


@lru_cache(None)
def _raw_motion():
    lm = np.load(DIR / "layout_motion.npz", allow_pickle=True)
    tl = np.load(DIR / "taxel_layout_368.npz", allow_pickle=True)
    xyz = lm["xyz"].astype(np.float64)
    # In layout_motion.npz, columns of bases[i] are (u, v, n) -> transpose to row-major!
    axes = lm["bases"].astype(np.float64).transpose(0, 2, 1)
    pad_index = lm["pad_index"].astype(int)
    hosts = [str(h) for h in lm["hosts"]]
    patch_names = [str(p) for p in lm["patch_names"]]
    # Unique host body per pad id (0..17)
    pad_hosts = []
    for pid in range(len(patch_names)):
        sel = np.flatnonzero(pad_index == pid)
        pad_hosts.append(hosts[sel[0]])
    uv_canvas = tl["uv_canvas"].astype(np.float64)
    taxel_uv = lm["taxel_uv_m"].astype(np.float64)
    return xyz, axes, pad_index, pad_hosts, patch_names, uv_canvas, taxel_uv


def _chart_for(pid, body):
    xyz, axes, pad_index, _, _, _, _ = _raw_motion()
    sel = pad_index == pid
    pts = xyz[sel]
    nrm = axes[sel, 2]
    nz = _unit(nrm.mean(0))
    proj = pts @ nz
    top = proj >= np.percentile(proj, 85)
    origin = pts[top].mean(0)
    origin = origin + (proj.max() - origin @ nz) * nz
    ref = np.array([1.0, 0.0, 0.0]) if abs(nz[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    vy = _unit(np.cross(nz, ref))
    ux = np.cross(vy, nz)
    return body, _tf(np.stack([ux, vy, nz], axis=1), origin)


@lru_cache(None)
def mounts():
    return [_chart_for(pid, bn) for pid, bn in zip(PINCH_PADS, PINCH_BODIES)]


def fk(q):
    """Forward kinematics for all LEAP bodies in XML palm/world frame."""
    nodes, joint_order, bounds = _xml_tree()
    qmap = dict(zip(joint_order, q)) if not isinstance(q, dict) else q
    T = {}
    for name, parent, pos, R, jinfo in nodes:
        Tp = np.eye(4) if parent is None else T[parent]
        Tloc = _tf(R, pos)
        if jinfo is not None:
            jn, ax, rng, jpos = jinfo
            ang = float(qmap.get(jn, 0.0))
            assert rng[0] - 1e-5 <= ang <= rng[1] + 1e-5, (jn, ang, rng)
            Rj = Rotation.from_rotvec(ax * ang).as_matrix()
            Tloc = Tloc @ _tf(np.eye(3), jpos) @ _tf(Rj, np.zeros(3)) @ _tf(np.eye(3), -jpos)
        T[name] = Tp @ Tloc
    return T


def layout(rigid=False):
    """Return (centers, axes, pad_index, global_ids)."""
    xyz, axes, pad_index, _, _, _, _ = _raw_motion()
    if rigid:
        return xyz.copy(), axes.copy(), pad_index.copy(), np.arange(len(xyz))
    ms = mounts()
    c_list, a_list, p_list, g_list = [], [], [], []
    for pad_i, (pid, (_, T_m)) in enumerate(zip(PINCH_PADS, ms)):
        sel = np.flatnonzero(pad_index == pid)
        R_m = T_m[:3, :3]
        t_m = T_m[:3, 3]
        c_list.append((xyz[sel] - t_m) @ R_m)
        a_list.append(axes[sel] @ R_m)
        p_list.append(np.full(len(sel), pad_i, dtype=int))
        g_list.append(sel.astype(int))
    return (
        np.concatenate(c_list, axis=0),
        np.concatenate(a_list, axis=0),
        np.concatenate(p_list, axis=0),
        np.concatenate(g_list, axis=0),
    )


def display_uv(rigid=False):
    _, _, pad_index, _, _, uv_canvas, taxel_uv = _raw_motion()
    if rigid:
        return uv_canvas
    return [taxel_uv[pad_index == pid] for pid in PINCH_PADS]


def _pinch_qmap(a):
    qm = dict(IDLE_FINGERS_Q)
    qm.update(zip(PINCH_JOINTS, a))
    return qm


def _pads(a):
    T = fk(_pinch_qmap(a))
    return [T[b] @ M for b, M in mounts()]


def _orientation(l, r):
    # Reference back toward palm center T["palm"][:3, 3] so palm always stays above (+Z).
    T0 = fk(IDLE_FINGERS_Q)
    palm_p = T0["palm"][:3, 3]
    c = 0.5 * (l[:3, 3] + r[:3, 3])
    e = _unit(r[:3, 3] - l[:3, 3])
    x = _unit(np.cross(e, palm_p - c))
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
    seed = np.array([1.08, 0.16, 0.72, 0.15, 1.56, 0.09, 0.44, -0.11])
    grid_mm = np.linspace(g, opening, 61)
    q_cur = _solve_pinch(grid_mm[0], seed)
    frames = []
    _, joint_order, _ = _xml_tree()
    for dm in grid_mm:
        q_cur = _solve_pinch(dm, q_cur)
        l, r = _pads(q_cur)
        W, c = _orientation(l, r)
        qm = _pinch_qmap(q_cur)
        q16 = np.array([qm.get(jn, 0.0) for jn in joint_order])
        frames.append(
            (
                np.linalg.norm(r[:3, 3] - l[:3, 3]),
                q16,
                W,
                c,
                np.stack([W @ l[:3, :3], W @ r[:3, :3]]).transpose(0, 2, 1),
            )
        )
    d, j, w, c, b = map(np.array, zip(*frames))
    assert np.all(np.diff(d) > 0.0), "Non-monotonic LEAP pinch path"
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


def _skin_mesh_in_body(body_name):
    """Return exact (V, F) of outer_skin_v1_3_1.stl in if_ds or th_ds body frame."""
    import mujoco as mj

    lr = ET.parse(DIR / "leapXela_base_model.xml").getroot()
    lr.find("compiler").set("meshdir", str(DIR / "meshes"))
    model = mj.MjModel.from_xml_string(ET.tostring(lr, encoding="unicode"))
    gid_th = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "th_ds_tip")
    mid = model.geom_dataid[gid_th]
    vs, vn = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
    fs, fn = model.mesh_faceadr[mid], model.mesh_facenum[mid]
    V0 = model.mesh_vert[vs : vs + vn].astype(np.float64)
    F0 = model.mesh_face[fs : fs + fn].astype(np.int32)
    q_th = model.geom_quat[gid_th]
    R_th = Rotation.from_quat([q_th[1], q_th[2], q_th[3], q_th[0]]).as_matrix()
    p_th = model.geom_pos[gid_th].astype(np.float64)
    if body_name == "th_ds":
        return V0 @ R_th.T + p_th, F0
    # Match if_ds visual frame shift (same X/Z center as th_ds, +5 mm in Y)
    p_if = p_th + np.array([0.0, 0.0050003, -0.000004])
    return V0 @ R_th.T + p_if, F0


def build():
    """Build 3D CAD-SDF cache for if_tip (pad 0) and th_tip (pad 1) with exact 2.09 mm silicone skin."""
    from .surface_contact import build_sdf_cache, _compute_sdf_points

    xyz, axes, pad_index, _, _, _, _ = _raw_motion()
    ms = mounts()
    specs = []
    for pad_i, (pid, (bn, T_m)) in enumerate(zip(PINCH_PADS, ms)):
        V_body, F_body = _skin_mesh_in_body(bn)
        R_m = T_m[:3, :3]
        t_m = T_m[:3, 3]
        V = (V_body - t_m) @ R_m
        sel = pad_index == pid
        sp = (xyz[sel] - t_m) @ R_m
        ax = axes[sel] @ R_m
        sd0 = _compute_sdf_points(V, F_body, sp)
        off = float(np.median(sd0))
        specs.append(
            dict(
                V=V,
                F=F_body,
                site_p=sp,
                site_u=ax[:, 0],
                site_v=ax[:, 1],
                site_n=ax[:, 2],
                surface_offset=off,
                r_sense=0.0052,
                min_normal_dot=0.20,
            )
        )
    build_sdf_cache(ROOT / "leap_sdf.npz", specs, step=0.0005, pad_margin=0.003, front_margin=0.0025)


def surface_spec():
    _, _, pad_index, _, _, _, _ = _raw_motion()
    gids = np.concatenate([np.flatnonzero(pad_index == pid) for pid in PINCH_PADS])
    return dict(
        sdf_path=ROOT / "leap_sdf.npz",
        r_cap=0.0014,
        sub_caps=4,
        mu=MU,
        tip=REV,
        active_channels=[30, 30],
        global_ids=gids,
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
        cap=800000 if opts["method"] == "hydro" else 260000,
        cad_rim=False,
    )


if __name__ == "__main__":
    build()
