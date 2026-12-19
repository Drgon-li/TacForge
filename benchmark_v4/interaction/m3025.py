"""PAXINI M3025 four-bar parallel gripper, kinematics, and CAD-SDF sensor geometry."""

from functools import lru_cache
import json
import xml.etree.ElementTree as ET
import numpy as np
from .op3 import ASSETS, ROOT, ease

DIR = ASSETS / "m3025"
# World rotation from MJCF base_link frame: +X_mjcf (right jaw) -> +Y_world,
# +Y_mjcf (width) -> +X_world, +Z_mjcf (fingers) -> -Z_world (hanging from above).
W = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
# Local apex center of the M3025 silicone dome in left_m3025 / right_m3025 sensor frame.
PAD_ORIGIN = np.array([0.0, 0.01418725, 0.00605254])
PITCH = 0.003175
REV = "m3025-parallel-77-r1"
MU = 0.5
# opening_mm, gap_mm, pad_center_mm, descent_mm
GRASPS = {
    "foam": (36.0, 19.5, [0.0, 0.0, 18.0], 34.0),
    "rubber_duck_toy": (48.0, 7.5, [5.0, 0.0, 42.0], 30.0),
}


@lru_cache(None)
def _sensor_cfg():
    cfg = json.loads((DIR / "m3025.json").read_text())
    pts = np.asarray(cfg["positions_m"], dtype=np.float64) - PAD_ORIGIN
    nrm = np.asarray(cfg["outward_normals_sensor"], dtype=np.float64)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    # Build orthonormal (u, v, n) per taxel with u close to +X and v close to +Y.
    ref_x = np.broadcast_to([1.0, 0.0, 0.0], nrm.shape)
    v = np.cross(nrm, ref_x)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    u = np.cross(v, nrm)
    axes = np.stack([u, v, nrm], axis=1)  # (77, 3, 3) rows = u, v, n in pad chart frame
    uv_path = DIR / "m3025_layout_77.npz"
    uv_2d = (
        np.asarray(np.load(uv_path)["layout_uv_m"], dtype=np.float64)
        if uv_path.exists()
        else pts[:, :2].copy()
    )
    return pts, axes, uv_2d


def layout():
    """Return (centers (154,3), axes (154,3,3), pad_index (154,), global_ids (154,))."""
    pts, axes, _ = _sensor_cfg()
    return (
        np.tile(pts, (2, 1)),
        np.tile(axes, (2, 1, 1)),
        np.repeat([0, 1], 77),
        np.arange(154),
    )


def display_uv():
    """2D taxel coordinates in meters for 2D array visualization."""
    return _sensor_cfg()[2]


def build():
    """Tabulate exact 4-bar linkage FK over stroke and build 3D CAD-SDF cache."""
    import mujoco as mj
    from .surface_contact import build_sdf_cache

    xml_path = DIR / "mujoco/gripper_custom_tactile.xml"
    root = ET.parse(xml_path).getroot()
    root.find("compiler").set("meshdir", str(xml_path.parent / "converted_meshes"))
    root.find(".//mesh[@name='m3025_surface_hull']").set("file", "collision_convex_hull.obj")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mj.MjData(model)
    init_q = np.load(DIR / "initial_qpos.npy")
    data.qpos[:] = init_q[: model.nq]
    mj.mj_forward(model, data)

    body_names = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, i) for i in range(1, model.nbody)]
    bl = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "left_m3025")
    br = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_m3025")

    # Sweep motor command from closed (-0.005) to fully open (-0.545) smoothly.
    controls = np.linspace(-0.005, -0.545, 221)
    # Warm-start at first point
    data.ctrl[0] = controls[0]
    for _ in range(3000):
        mj.mj_step(model, data)

    gaps = []
    mids = []
    pad_o = []
    pad_b = []
    body_T = []
    for u in controls:
        data.ctrl[0] = float(u)
        for _ in range(600):
            mj.mj_step(model, data)
        # World-rotated transforms of all bodies
        Ts = np.zeros((len(body_names), 4, 4), dtype=np.float64)
        for k, bid in enumerate(range(1, model.nbody)):
            Ts[k, :3, :3] = W @ data.xmat[bid].reshape(3, 3)
            Ts[k, :3, 3] = W @ data.xpos[bid]
            Ts[k, 3, 3] = 1.0
        # Pad 0 = left_m3025 (-Y), Pad 1 = right_m3025 (+Y)
        pl = W @ (data.xpos[bl] + data.xmat[bl].reshape(3, 3) @ PAD_ORIGIN)
        pr = W @ (data.xpos[br] + data.xmat[br].reshape(3, 3) @ PAD_ORIGIN)
        Rl = W @ data.xmat[bl].reshape(3, 3)
        Rr = W @ data.xmat[br].reshape(3, 3)
        # Rows of basis are local X, Y, Z axes in world -> transpose of R!
        gaps.append(float(pr[1] - pl[1]))
        mids.append(0.5 * (pl + pr))
        pad_o.append(np.stack([pl, pr]))
        pad_b.append(np.stack([Rl.T, Rr.T]))
        body_T.append(Ts)

    gaps = np.asarray(gaps)
    mids = np.asarray(mids)
    pad_o = np.asarray(pad_o)
    pad_b = np.asarray(pad_b)
    body_T = np.asarray(body_T)
    assert np.all(np.diff(gaps) > 0), f"Non-monotonic M3025 gap: min diff={np.diff(gaps).min()}"
    print(f"M3025 4-bar gap range: {gaps[0]*1e3:.2f} .. {gaps[-1]*1e3:.2f} mm ({len(gaps)} samples)")
    np.savez_compressed(
        ROOT / "m3025_parallel.npz",
        gap=gaps,
        ctrl=controls,
        mid=mids,
        pad_o=pad_o,
        pad_b=pad_b,
        body_names=np.asarray(body_names),
        body_T=body_T,
    )

    # Build 3D CAD-SDF cache for left_m3025 & right_m3025 (identical local CAD geometry!)
    dm = np.load(DIR / "display_meshes.npz", allow_pickle=True)
    idx_lm = list(dm["names"]).index("left_m3025")
    V_pad = dm[f"v{idx_lm}"].astype(np.float64) - PAD_ORIGIN
    F_pad = dm[f"f{idx_lm}"].astype(np.int32)
    pts, axes, _ = _sensor_cfg()
    spec = dict(
        V=V_pad,
        F=F_pad,
        site_p=pts,
        site_u=axes[:, 0],
        site_v=axes[:, 1],
        site_n=axes[:, 2],
        surface_offset=0.0,
        r_sense=0.0024,
        min_normal_dot=0.25,
    )
    build_sdf_cache(
        ROOT / "m3025_sdf.npz", [spec, spec], step=0.00035, pad_margin=0.003, front_margin=0.0025
    )


@lru_cache(None)
def table():
    return dict(np.load(ROOT / "m3025_parallel.npz", allow_pickle=True))


@lru_cache(None)
def sdf_data():
    return dict(np.load(ROOT / "m3025_sdf.npz"))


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


def fk(gap_m):
    """Interpolate all 9 M3025 body transforms (already in world-rotated frame) at aperture gap_m."""
    tab = table()
    g = tab["gap"]
    assert g[0] - 1e-6 <= gap_m <= g[-1] + 1e-6, (gap_m, g[0], g[-1])
    T_all = tab["body_T"]
    interp = np.array([np.interp(gap_m, g, col) for col in T_all.reshape(len(g), -1).T]).reshape(
        T_all.shape[1:]
    )
    # Re-orthonormalize each 3x3 rotation block
    for k in range(len(interp)):
        U, _, Vt = np.linalg.svd(interp[k, :3, :3])
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = U @ Vt
        interp[k, :3, :3] = R
    mid = np.array([np.interp(gap_m, g, x) for x in tab["mid"].T])
    return {str(n): interp[k] for k, n in enumerate(tab["body_names"])}, mid


def poses(shape, bench, time, gap, toe, center, opening, restore, retreat=0.0):
    if bench or toe or retreat:
        raise ValueError("M3025 requires two symmetric 4-bar jaws")
    t = np.asarray(time)
    tab = table()
    if not max(0.0, tab["gap"][0]) < 0.001 * gap < 0.001 * opening <= tab["gap"][-1]:
        raise ValueError(("M3025 stroke", gap, opening, tab["gap"][[0, -1]] * 1e3))
    w = ease(t, 0.145, 0.455) - ease(t, 1.81, 2.035)
    c0, c1 = np.interp(np.array([opening, gap]) * 0.001, tab["gap"], tab["ctrl"])
    # Interpolate aperture linearly in motor command space (exact single-motor drive).
    g = np.interp(c0 + (c1 - c0) * w, tab["ctrl"][::-1], tab["gap"][::-1])
    g_tab = tab["gap"]
    rel_o = tab["pad_o"] - tab["mid"][:, None, :]
    O_rel = np.stack(
        [np.interp(g, g_tab, col) for col in rel_o.reshape(len(g_tab), -1).T], axis=1
    ).reshape(len(t), 2, 3)
    B = np.stack(
        [np.interp(g, g_tab, col) for col in tab["pad_b"].reshape(len(g_tab), -1).T], axis=1
    ).reshape(len(t), 2, 3, 3)
    B = _orthonormalize(B)

    traj = np.zeros((len(t), 3))
    traj[:] = np.asarray(center) * 0.001
    traj[:, 0] += 0.028 * ease(t, 0.985, 1.305)
    traj[:, 2] += 0.034 * ease(t, 0.535, 0.865) - 0.001 * restore * ease(t, 1.43, 1.76)
    return O_rel + traj[:, None, :], B


def surface_spec():
    return dict(
        sdf_path=ROOT / "m3025_sdf.npz",
        r_cap=0.00075,
        sub_caps=4,
        mu=MU,
        tip=REV,
        active_channels=[77, 77],
        global_ids=np.arange(154),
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
