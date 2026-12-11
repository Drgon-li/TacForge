"""M3025 multi-shape x multi-pose grasps (Box & T-Block) across spring_balls, hydroelastic, and online_sdf."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from benchmark_v4.actuators.paths import asset_dir, require_fresh_output
from benchmark_v4.actuators.registry import spring_profile
from benchmark_v4.actuators.runtime import Region, contact_array, install_hydro_runtime
from benchmark_v4.actuators.sdf_math import BoxSensor, clipped_box_patch, front_mesh_from_obj, load_obj_triangles
from benchmark_v4.actuators.spring_m3025 import ramp

TABLE_TOP_Z = 0.014
G_ACC = 9.81

BOX_SX, BOX_SY, BOX_SZ = 0.024, 0.036, 0.042
BOX_MASS = 0.045

TB_STEM = (0.022, 0.030, 0.036)
TB_HEAD = (0.038, 0.030, 0.014)
TB_MASS = 0.045
_VOL_STEM = TB_STEM[0] * TB_STEM[1] * TB_STEM[2]
_VOL_HEAD = TB_HEAD[0] * TB_HEAD[1] * TB_HEAD[2]
TB_MASS_STEM = TB_MASS * _VOL_STEM / (_VOL_STEM + _VOL_HEAD)
TB_MASS_HEAD = TB_MASS * _VOL_HEAD / (_VOL_STEM + _VOL_HEAD)

CASES: dict[str, dict[str, Any]] = {
    "box_top_narrow_center": {
        "title_zh": "长方体 · 顶视 0° 居中窄面平贴抓",
        "title_en": "Box · Top-Down 0° Centered Narrow-Face Flat Grasp",
        "shape": "box",
        "shape_zh": "长方体 (24×36×42 mm, 45 g)",
        "pose_group": "pose_1_vertical_centered",
        "pose_zh": "顶视 0° 居中平贴（夹持 24 mm 窄面，质心零偏置）",
        "mass_kg": BOX_MASS,
        "object_geoms": [
            {"name": "load_box", "type": "box", "pos": [0.0, 0.0, 0.0], "half_size": [BOX_SX / 2, BOX_SY / 2, BOX_SZ / 2], "mass": BOX_MASS, "rgba": [0.85, 0.50, 0.16, 1.0]}
        ],
        "object_init_pos": [0.0, 0.0, TABLE_TOP_Z + BOX_SZ / 2],
        "object_init_euler_xyz_deg": [0.0, 0.0, 0.0],
        "gripper_pitch_x_deg": 0.0,
        "grasp_target_world": [0.0, 0.0, TABLE_TOP_Z + 0.023],
        "u_open": -0.44,
        "u_close": -0.14,
        "forcerange": 0.65,
        "lift_m": 0.044,
        "place_m": 0.0005,
        "grip_width_mm": 24.0,
    },
    "box_oblique25_wide_offcenter": {
        "title_zh": "长方体 · 换宽面 + 25° 倾斜 + 偏心 6 mm 抓",
        "title_en": "Box · 90° Wide-Face + 25° Oblique Pitch + 6 mm Off-Center Grasp",
        "shape": "box",
        "shape_zh": "长方体 (24×36×42 mm, 45 g)",
        "pose_group": "pose_2_oblique_offcenter",
        "pose_zh": "换面 90° 夹持 36 mm 宽面 + 夹爪倾斜 25° + 纵向偏心 +6 mm",
        "mass_kg": BOX_MASS,
        "object_geoms": [
            {"name": "load_box", "type": "box", "pos": [0.0, 0.0, 0.0], "half_size": [BOX_SX / 2, BOX_SY / 2, BOX_SZ / 2], "mass": BOX_MASS, "rgba": [0.85, 0.50, 0.16, 1.0]}
        ],
        "object_init_pos": [0.0, 0.0, TABLE_TOP_Z + BOX_SZ / 2],
        "object_init_euler_xyz_deg": [0.0, 0.0, 90.0],
        "gripper_pitch_x_deg": 25.0,
        "grasp_target_world": [0.0, 0.006, TABLE_TOP_Z + 0.026],
        "u_open": -0.52,
        "u_close": -0.16,
        "forcerange": 0.85,
        "lift_m": 0.044,
        "place_m": 0.001,
        "grip_width_mm": 36.0,
    },
    "tblock_upright_head_0deg": {
        "title_zh": "T 形阶梯块 · 立姿顶视 0° 上翼宽头居中抓",
        "title_en": "T-Block · Upright Top-Down 0° Wide-Flange Head Grasp",
        "shape": "tblock",
        "shape_zh": "T 形阶梯块 (柄 22×30×36 + 宽头 38×30×14 mm, 45 g)",
        "pose_group": "pose_1_vertical_centered",
        "pose_zh": "立姿顶视 0° 居中夹持 38 mm 上翼宽头（窄柄悬垂于下方）",
        "mass_kg": TB_MASS,
        "object_geoms": [
            {"name": "load_stem", "type": "box", "pos": [0.0, 0.0, -0.007], "half_size": [TB_STEM[0] / 2, TB_STEM[1] / 2, TB_STEM[2] / 2], "mass": TB_MASS_STEM, "rgba": [0.22, 0.56, 0.78, 1.0]},
            {"name": "load_head", "type": "box", "pos": [0.0, 0.0, +0.018], "half_size": [TB_HEAD[0] / 2, TB_HEAD[1] / 2, TB_HEAD[2] / 2], "mass": TB_MASS_HEAD, "rgba": [0.16, 0.42, 0.66, 1.0]},
        ],
        "object_init_pos": [0.0, 0.0, TABLE_TOP_Z + 0.025],
        "object_init_euler_xyz_deg": [0.0, 0.0, 0.0],
        "gripper_pitch_x_deg": 0.0,
        "grasp_target_world": [0.0, 0.0, TABLE_TOP_Z + 0.0585],
        "u_open": -0.54,
        "u_close": -0.24,
        "forcerange": 0.62,
        "lift_m": 0.044,
        "place_m": 0.0005,
        "grip_width_mm": 38.0,
    },
    "tblock_side_stem_tilt22": {
        "title_zh": "T 形阶梯块 · 侧卧悬臂 22° 斜抓窄柄",
        "title_en": "T-Block · Side-Lying 90° Cantilevered + 22° Oblique Narrow-Stem Grasp",
        "shape": "tblock",
        "shape_zh": "T 形阶梯块 (柄 22×30×36 + 宽头 38×30×14 mm, 45 g)",
        "pose_group": "pose_2_oblique_offcenter",
        "pose_zh": "物体侧卧 90°（38 mm 重头水平悬臂）+ 夹爪倾斜 22° 夹持 22 mm 窄柄",
        "mass_kg": TB_MASS,
        "object_geoms": [
            {"name": "load_stem", "type": "box", "pos": [0.0, 0.0, -0.007], "half_size": [TB_STEM[0] / 2, TB_STEM[1] / 2, TB_STEM[2] / 2], "mass": TB_MASS_STEM, "rgba": [0.22, 0.56, 0.78, 1.0]},
            {"name": "load_head", "type": "box", "pos": [0.0, 0.0, +0.018], "half_size": [TB_HEAD[0] / 2, TB_HEAD[1] / 2, TB_HEAD[2] / 2], "mass": TB_MASS_HEAD, "rgba": [0.16, 0.42, 0.66, 1.0]},
        ],
        "object_init_pos": [0.0, 0.0, TABLE_TOP_Z + 0.015],
        "object_init_euler_xyz_deg": [-90.0, 0.0, 0.0],
        "gripper_pitch_x_deg": -22.0,
        "grasp_target_world": [0.0, -0.0075, TABLE_TOP_Z + 0.022],
        "u_open": -0.44,
        "u_close": -0.10,
        "forcerange": 0.88,
        "lift_m": 0.044,
        "place_m": 0.001,
        "grip_width_mm": 22.0,
    },
}

MP_PHASES = ("preclose", "close", "grip_hold", "lift", "lift_settle", "lift_hold", "place", "release", "settle_released")
MP_BOUNDARIES = (0.35, 1.10, 1.35, 2.05, 2.20, 2.80, 3.40, 3.85)


def _xyz(vals) -> str:
    return " ".join(f"{float(v):.8g}" for v in vals)


def compute_base_pose(spec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    R_down = Rotation.from_quat([1.0, 0.0, 0.0, 0.0])
    R_tilt = Rotation.from_euler("x", spec["gripper_pitch_x_deg"], degrees=True)
    R_base = (R_tilt * R_down).as_matrix()
    q_xyzw = Rotation.from_matrix(R_base).as_quat()
    q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
    p_tip_local = np.array([0.0, 0.0, 0.2013])
    base_pos = np.asarray(spec["grasp_target_world"], dtype=np.float64) - R_base @ p_tip_local
    lift_axis_local = R_base.T @ np.array([0.0, 0.0, 1.0])
    return base_pos, q_wxyz, lift_axis_local


def verify_watertight_mesh(verts: np.ndarray, faces: np.ndarray, expected_vol: float) -> None:
    edges: dict[tuple[int, int], int] = {}
    for tri in faces:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((a, b), (b, c), (c, a)):
            edges[(u, v)] = edges.get((u, v), 0) + 1
    for (u, v), cnt in edges.items():
        if cnt != 1 or edges.get((v, u), 0) != 1:
            raise ValueError(f"Non-manifold / non-watertight edge ({u},{v}) cnt={cnt}")
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if abs(vol - expected_vol) > 1e-9:
        raise ValueError(f"Watertight volume mismatch: got {vol:.12g}, expected {expected_vol:.12g}")


def build_watertight_object_mesh(spec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    geoms = spec["object_geoms"]
    if spec["shape"] == "box" and len(geoms) == 1:
        cx, cy, cz = geoms[0]["pos"]
        hx, hy, hz = geoms[0]["half_size"]
        verts = np.array(
            [
                [cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz], [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz],
                [cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz], [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz],
            ],
            dtype=np.float64,
        )
        faces = np.array(
            [[0, 3, 2], [0, 2, 1], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6], [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5]],
            dtype=np.int32,
        )
        verify_watertight_mesh(verts, faces, 8.0 * hx * hy * hz)
        return verts, faces
    if spec["shape"] == "tblock" and len(geoms) == 2:
        stem = next(g for g in geoms if g["name"] == "load_stem")
        head = next(g for g in geoms if g["name"] == "load_head")
        sx, sy, sz = stem["half_size"]
        hx, hy, hz = head["half_size"]
        z_bot, z_step, z_top = stem["pos"][2] - sz, stem["pos"][2] + sz, head["pos"][2] + hz
        poly_xz = [(-sx, z_bot), (+sx, z_bot), (+sx, z_step), (+hx, z_step), (+hx, z_top), (-hx, z_top), (-hx, z_step), (-sx, z_step)]
        verts = np.array([[x, -hy, z] for x, z in poly_xz] + [[x, +hy, z] for x, z in poly_xz], dtype=np.float64)
        front_tris = [[0, 1, 2], [0, 2, 7], [6, 7, 5], [7, 4, 5], [7, 2, 4], [2, 3, 4]]
        back_tris = [[c + 8, b + 8, a + 8] for a, b, c in front_tris]
        side_tris = []
        for i in range(8):
            j = (i + 1) % 8
            side_tris.append([i, i + 8, j + 8])
            side_tris.append([i, j + 8, j])
        faces = np.array(front_tris + back_tris + side_tris, dtype=np.int32)
        verify_watertight_mesh(verts, faces, 8.0 * sx * sy * sz + 8.0 * hx * hy * hz)
        return verts, faces
    raise ValueError(f"Unsupported object shape: {spec['shape']}")


def build_scene_xml(case_name: str, springs: bool, assets_root: Path | str | None = None) -> str:
    spec = CASES[case_name]
    m3025_dir = asset_dir("m3025", assets_root)
    src = m3025_dir / "mujoco" / "gripper_custom_tactile.xml"
    root = ET.parse(src).getroot()
    root.find("compiler").set("meshdir", str(src.parent / "converted_meshes"))
    root.find(".//mesh[@name='m3025_surface_hull']").set("file", "collision_convex_hull.obj")
    root.find("option").set("timestep", ".0001")
    root.find("option").set("cone", "elliptic")
    fr = float(spec["forcerange"])
    root.find("actuator/position").set("forcerange", f"{-fr} {fr}")

    base_pos, base_quat_wxyz, lift_axis_local = compute_base_pose(spec)
    base = root.find(".//body[@name='base_link']")
    base.set("pos", _xyz(base_pos))
    base.set("quat", _xyz(base_quat_wxyz))
    ET.SubElement(base, "joint", name="lift", type="slide", axis=_xyz(lift_axis_local))
    ET.SubElement(root.find("actuator"), "position", name="hoist", joint="lift", kp="30000", kv="260")

    w = root.find("worldbody")
    ET.SubElement(w, "geom", name="support", type="box", pos="0 0 .007", size=".10 .08 .007", contype="4", conaffinity="1", friction=".7 .005 .0001")
    obj_q_xyzw = Rotation.from_euler("xyz", spec["object_init_euler_xyz_deg"], degrees=True).as_quat()
    obj_q_wxyz = [obj_q_xyzw[3], obj_q_xyzw[0], obj_q_xyzw[1], obj_q_xyzw[2]]
    obj = ET.SubElement(w, "body", name="target_object", pos=_xyz(spec["object_init_pos"]), quat=_xyz(obj_q_wxyz))
    ET.SubElement(obj, "freejoint", name="free_object")
    for g in spec["object_geoms"]:
        ET.SubElement(obj, "geom", name=g["name"], type=g["type"], pos=_xyz(g["pos"]), size=_xyz(g["half_size"]), mass=f"{g['mass']:.8g}", friction=".8 .005 .0001", contype="1", conaffinity="6", solref=".006 1", rgba=_xyz(g["rgba"]))

    if springs:
        cfg = json.loads((m3025_dir / "m3025.json").read_text(encoding="utf-8"))
        v41 = spring_profile()
        law = v41["mechanics"]
        radius = law["radius_m"]
        for k, side in enumerate(("left", "right")):
            host = root.find(f".//body[@name='{side}_m3025']")
            geom = host.find("geom")
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
            for j, (p, n) in enumerate(zip(cfg["positions_m"], cfg["outward_normals_sensor"])):
                n_vec = np.asarray(n, dtype=np.float64)
                n_vec /= np.linalg.norm(n_vec)
                ch = k * 77 + j
                ball = ET.SubElement(host, "body", name=f"ball_{ch:03d}", pos=_xyz(np.asarray(p) - radius * n_vec))
                ET.SubElement(ball, "joint", name=f"spring_{ch:03d}", type="slide", axis=_xyz(n_vec), armature=str(law["armature_kg"]), damping=str(law["c_ns_m"]), stiffness=str(law["k_n_m"]), range=_xyz(law["travel_range_m"]))
                ET.SubElement(ball, "geom", name=f"taxel_{ch:03d}", type="sphere", size=str(radius), mass=str(law["mass_kg"]), solref=".0006 1", solimp=_xyz(v41["contact"]["solimp"]), friction=".8 0 0", contype="2", conaffinity="1")

    return ET.tostring(root, encoding="unicode")


def _setup_m3025_cpu(case_name: str, springs: bool, assets_root: Path | str | None = None):
    import mujoco as mj
    import newton

    spec = CASES[case_name]
    m3025_dir = asset_dir("m3025", assets_root)
    xml_nospring = build_scene_xml(case_name, False, assets_root)
    xml = build_scene_xml(case_name, True, assets_root) if springs else xml_nospring
    ref = mj.MjModel.from_xml_string(xml_nospring)
    initial = np.load(m3025_dir / "initial_qpos.npy").copy()
    ref_d = mj.MjData(ref)
    ref_d.qpos[:] = initial
    obj_jadr = ref.jnt_qposadr[mj.mj_name2id(ref, mj.mjtObj.mjOBJ_JOINT, "free_object")]
    ref_d.qpos[obj_jadr : obj_jadr + 3] = [0.0, 0.5, 0.2]
    ref_d.ctrl[0] = float(spec["u_open"])
    ref_d.ctrl[1] = 0.0
    for _ in range(3000):
        mj.mj_step(ref, ref_d)
    initial_open = ref_d.qpos.copy()

    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    newton.solvers.SolverMuJoCo.register_custom_attributes(b)
    b.add_mjcf(xml, collapse_fixed_joints=False, parse_visuals=False, parse_sites=True, ctrl_direct=True)
    by_joint = {n.split("/")[-1]: j for j, n in enumerate(b.joint_label)}
    for j in range(ref.njnt):
        name = mj.mj_id2name(ref, mj.mjtObj.mjOBJ_JOINT, j)
        if name == "free_object":
            continue
        b.joint_q[b.joint_q_start[by_joint[name]]] = initial_open[ref.jnt_qposadr[j]]

    model = b.finalize(device="cpu")
    solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=True, use_mujoco_contacts=True, integrator="implicitfast", cone="elliptic", iterations=100, skip_visual_only_geoms=True)
    mm = solver.mj_model
    root = ET.fromstring(xml)
    source_sites = {s.get("name"): (body.get("name"), np.fromstring(s.get("pos", "0 0 0"), sep=" ")) for body in root.iter("body") for s in body.findall("site")}
    for ei, conn in enumerate(root.find("equality").findall("connect")):
        if mm.eq_type[ei] != mj.mjtEq.mjEQ_CONNECT or mm.eq_objtype[ei] != mj.mjtObj.mjOBJ_BODY:
            continue
        for side, body_id in enumerate((mm.eq_obj1id[ei], mm.eq_obj2id[ei])):
            body_name, local = source_sites[conn.get(f"site{side + 1}")]
            mm.eq_data[ei, side * 3 : side * 3 + 3] = local
    original = mj.MjModel.from_xml_string(xml)
    if solver.newton_shape_to_mjc_geom is None:
        solver._create_inverse_shape_mapping()
    for label, geom in zip(model.shape_label, solver.newton_shape_to_mjc_geom.numpy().ravel()):
        if geom < 0:
            continue
        origin = mj.mj_name2id(original, mj.mjtObj.mjOBJ_GEOM, label.split("/")[-1])
        if origin >= 0:
            mm.geom_contype[geom] = original.geom_contype[origin]
            mm.geom_conaffinity[geom] = original.geom_conaffinity[origin]
    for j in range(mm.nu):
        mm.actuator_gainprm[j] = original.actuator_gainprm[j]
        mm.actuator_biasprm[j] = original.actuator_biasprm[j]
    s0, s1 = model.state(), model.state()
    ctl = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    mapping = solver.newton_shape_to_mjc_geom.numpy().ravel()
    labs = {name.split("/")[-1]: int(g) for name, g in zip(model.shape_label, mapping) if g >= 0}
    bodies = {n.split("/")[-1]: i for i, n in enumerate(model.body_label)}
    return model, solver, ctl, s0, s1, labs, bodies


def run_online_sdf(case_name: str, out: Path, pulse_mm: float = 0.0, contact_profile: str | None = None, steps: int = 0, assets_root: Path | str | None = None) -> dict:
    import mujoco as mj

    out = require_fresh_output(out)
    out.mkdir(parents=True, exist_ok=True)
    spec = CASES[case_name]
    m3025_dir = asset_dir("m3025", assets_root)
    dt, window_n = 0.0005, 10
    model, solver, ctl, s0, s1, labs, bodies = _setup_m3025_cpu(case_name, springs=False, assets_root=assets_root)
    mm, dd = solver.mj_model, solver.mj_data
    pad_geoms = [labs[f"{side}_m3025_contact"] for side in ("left", "right")]
    object_geoms = {labs[g["name"]] for g in spec["object_geoms"]}
    sensor = BoxSensor(spec["object_geoms"][0], m3025_dir)
    normal = np.asarray(json.loads((m3025_dir / "m3025.json").read_text(encoding="utf-8"))["outward_normals_sensor"], dtype=np.float64)
    triangles, tree = front_mesh_from_obj(m3025_dir / "mujoco/converted_meshes/collision_convex_hull.obj", sensor.xyz, normal)
    pieces = [(np.array(g["pos"]), np.array(g["half_size"])) for g in spec["object_geoms"]]

    if contact_profile is None:
        contact_profile = "reference" if case_name == "box_top_narrow_center" else "torsional"
    if contact_profile == "torsional":
        if hasattr(mj.mjtDisableBit, "mjDSBL_MULTICCD"):
            mm.opt.disableflags &= ~int(mj.mjtDisableBit.mjDSBL_MULTICCD)
        if hasattr(mj.mjtEnableBit, "mjENBL_MULTICCD"):
            mm.opt.enableflags |= int(mj.mjtEnableBit.mjENBL_MULTICCD)
        mm.geom_condim[list(object_geoms) + pad_geoms] = 4

    sensor.footprint(np.zeros(3), np.eye(3), np.ones(3), np.eye(3))
    names = [str(n).split("/")[-1] for n in model.body_label]
    mj_ids = [next(i for x in (n, n.replace("/", "_"), n.split("/")[-1]) if (i := mj.mj_name2id(mm, mj.mjtObj.mjOBJ_BODY, x)) >= 0) for n in model.body_label]
    hosts = [names.index(f"{s}_m3025") for s in ("left", "right")]
    obj = names.index("target_object")
    u = ctl.mujoco.ctrl.numpy().copy()
    raw, rows, timing, commands = [], [], [], []
    area_frames, contact_counts, pad_poses, object_poses, support_vectors = [], [], [], [], []
    triggered = False
    begin = time.perf_counter()

    full_windows = 860
    full_steps = full_windows * window_n
    total_steps = min(steps, full_steps) if steps > 0 else full_steps
    windows_to_run = max(1, (total_steps + window_n - 1) // window_n)
    smoke_limited = bool(steps > 0 and total_steps < full_steps)
    steps_executed = 0

    for window in range(windows_to_run):
        substeps = min(window_n, total_steps - steps_executed)
        if substeps <= 0:
            break
        pad_sum = np.zeros((2, 3))
        other, floor, total = np.zeros(3), np.zeros(3), np.zeros(3)
        weights = np.zeros((2, 77, 6))
        areas = np.zeros_like(weights)
        counts = np.zeros(2, dtype=int)
        geom_time, physical_time = 0.0, 0.0
        window_start = time.perf_counter()
        w_start_s = steps_executed * dt
        for sub in range(substeps):
            step = window * window_n + sub
            steps_executed += 1
            t = step * dt
            close = ramp(t, 0.35, 1.10) - ramp(t, 3.40, 3.85)
            hoist = spec["lift_m"] * ramp(t, 1.35, 2.05) + (spec["place_m"] - spec["lift_m"]) * ramp(t, 2.80, 3.40)
            if pulse_mm and t >= 2.20 and rows and (-rows[-1][3][:, 2]).sum() > 0.1:
                triggered = True
            if triggered:
                hoist += 0.001 * pulse_mm * (ramp(t, 2.20, 2.42) - ramp(t, 2.48, 2.70))
            commands.append(hoist)
            u.flat[0] = spec["u_open"] + (spec["u_close"] - spec["u_open"]) * close
            u.flat[1] = hoist
            stamp = time.perf_counter()
            ctl.mujoco.ctrl.assign(u)
            s0.clear_forces()
            solver.step(s0, s1, ctl, None, dt)
            s0, s1 = s1, s0
            physical_time += time.perf_counter() - stamp
            pos = dd.xpos[mj_ids]
            rot = dd.xmat[mj_ids].reshape(-1, 3, 3)
            pad_poses.append(np.column_stack((pos[hosts], dd.xquat[[mj_ids[i] for i in hosts]][:, [1, 2, 3, 0]])))
            object_poses.append(np.r_[pos[obj], dd.xquat[mj_ids[obj]][[1, 2, 3, 0]]])
            if sub == substeps // 2:
                pose = np.column_stack((pos, dd.xquat[mj_ids][:, [1, 2, 3, 0]]))
                bases = rot[hosts].copy()
                orient = rot[obj].copy()
            loads = np.zeros((2, 3))
            for ic, c in enumerate(dd.contact):
                a, b = map(int, c.geom)
                if a not in object_geoms and b not in object_geoms:
                    continue
                sign = 1.0 if b in object_geoms else -1.0
                peer = a if b in object_geoms else b
                cf = np.zeros(6)
                mj.mj_contactForce(mm, dd, ic, cf)
                if not np.any(cf[:3]):
                    continue
                frame = c.frame.reshape(3, 3)
                on_obj = sign * (cf[:3] @ frame)
                toward = sign * frame[0]
                total += on_obj
                pad = pad_geoms.index(peer) if peer in pad_geoms else -1
                if pad >= 0 and toward @ rot[hosts[pad], :, 2] < 0.25:
                    pad = -1
                if pad >= 0:
                    loads[pad] -= on_obj
                    counts[pad] += 1
                else:
                    other += on_obj
                if peer == labs["support"]:
                    floor += on_obj
                raw.append((step, peer, pad, *c.pos, *toward, *on_obj, float(c.dist)))
            stamp = time.perf_counter()
            for pad, load in enumerate(loads):
                if np.linalg.norm(load) <= 1e-10:
                    continue
                for center, half in pieces:
                    sensor.center, sensor.half = center, half
                    footprint, surface = sensor.footprint(pos[hosts[pad]], rot[hosts[pad]], pos[obj], rot[obj])
                    if not footprint.any():
                        R = rot[hosts[pad]]
                        box_R = R.T @ rot[obj]
                        box_center = R.T @ (pos[obj] - pos[hosts[pad]]) + box_R @ center
                        footprint, surface = clipped_box_patch(triangles, tree, box_center, box_R, half)
                    weights[pad] += footprint
                    areas[pad] += surface
            geom_time += time.perf_counter() - stamp
            pad_sum += loads
        stamp = time.perf_counter()
        forces = np.zeros((2, 77, 3))
        valid = np.ones(2, bool)
        for pad in range(2):
            forces[pad], valid[pad] = sensor.forces(weights[pad], orient, pad_sum[pad] / float(substeps), bases[pad])
        geom_time += time.perf_counter() - stamp
        w_end_s = steps_executed * dt
        mid = (window * window_n + substeps // 2) * dt if substeps == window_n else 0.5 * (w_start_s + w_end_s)
        area_frames.append(areas.sum(2) / float(substeps))
        contact_counts.append(counts)
        support_vectors.append(floor / float(substeps))
        rows.append((mid, w_start_s, w_end_s, substeps, pose, bases, forces.reshape(154, 3), pad_sum / float(substeps), other / float(substeps), total / float(substeps), floor / float(substeps), valid, weights.sum(2)))
        timing.append((physical_time, geom_time, time.perf_counter() - window_start))

    elapsed = time.perf_counter() - begin
    ts, ts_start, ts_end, nsub, body, basis, force, target, other, total, floor, valid, weights = map(np.asarray, zip(*rows))
    phase = np.array(MP_PHASES)[np.searchsorted(MP_BOUNDARIES, ts, side="right")]
    objpose = body[:, obj]
    hold = phase == "lift_hold"
    released = phase == "settle_released"
    rebuilt = np.einsum("tpij,tpj->tpi", basis, force.reshape(-1, 2, 77, 3).sum(2))
    peak = float(np.linalg.norm(rebuilt - target, axis=-1).max())
    mg = spec["mass_kg"] * G_ACC
    objspec = dict(case_name=case_name, shape=spec["shape"], geoms=spec["object_geoms"], mass_kg=spec["mass_kg"], table_top_z_m=TABLE_TOP_Z, table_box_pos_m=[0, 0, 0.007], table_box_half_size_m=[0.1, 0.08, 0.007])
    timecost = np.array(timing)
    np.savez_compressed(
        out / "signals.npz",
        time_s=ts,
        pose_time_s=ts,
        window_start_s=ts_start,
        window_end_s=ts_end,
        window_substeps=nsub.astype(np.int16),
        phase=phase,
        force_uvn_N=force,
        body_names=names,
        body_pose_xyzw=body,
        basis_world=basis,
        object_pose_xyzw=objpose,
        object_mass_kg=spec["mass_kg"],
        object_shape=spec["shape"],
        object_spec_json=json.dumps(objspec),
        channel_id=np.arange(154),
        pad_index=np.arange(154) // 77,
        taxel_uv_m=np.tile(sensor.xyz[:, :2], (2, 1)),
        valid=np.repeat(valid, 77, axis=1),
        status_by_pad=(~valid).astype(int),
        rigid_pad_world_N=target,
        raw_pad_contact_force_world_N=-target,
        raw_pad_contact_count=contact_counts,
        raw_other_force_world_N=other - np.asarray(support_vectors),
        raw_support_force_world_N=support_vectors,
        cad_patch_taxel_mean_area_m2=area_frames,
        all_object_force_world_N=total,
        other_object_force_world_N=other,
        support_normal_force_N=floor[:, 2],
        sdf_weight_m3_sum_substeps=weights,
        patch_force_residual_world_N=rebuilt - target,
        command_hoist_m=commands,
        timing_physics_readout_window_s=timecost,
    )
    np.savez_compressed(
        out / "rigid_contacts.npz",
        contacts=np.array(raw),
        pad_pose_xyzw=pad_poses,
        object_pose_xyzw=object_poses,
        geom_names=[mj.mj_id2name(mm, mj.mjtObj.mjOBJ_GEOM, i) or "" for i in range(mm.ngeom)],
        columns=["substep", "peer_geom", "pad_or_minus_one", "x", "y", "z", "normal_x", "normal_y", "normal_z", "on_object_Fx", "on_object_Fy", "on_object_Fz", "distance_m"],
        dt_s=dt,
    )
    simulated_s = steps_executed * dt
    meta: dict[str, Any] = dict(
        contact_profile=contact_profile,
        case_name=case_name,
        title_zh=spec["title_zh"],
        shape_zh=spec["shape_zh"],
        pose_zh=spec["pose_zh"],
        asset="m3025",
        method="online_sdf",
        parent_method=None,
        physical_calibration=False,
        physics_backend="newton_mujoco_rigid",
        tactile_mode="online_inprocess_sdf",
        coupling_mode="online_one_way_readout",
        force_side="on_sensor",
        compression_sign="negative_F_n",
        semantics="estimated",
        unit="N",
        channels=154,
        dt_s=dt,
        window_substeps=int(nsub[-1]) if len(nsub) == 1 else window_n,
        frames=len(ts),
        valid_frames=int(valid.all(1).sum()),
        steps_executed=steps_executed,
        expected_steps=full_steps,
        simulated_s=simulated_s,
        full_duration_s=4.3,
        run_mode="smoke" if smoke_limited else "full",
        smoke_limited=smoke_limited,
        peak_pad_residual_N=peak,
        wall_step_loop_s=elapsed,
        realtime_factor=simulated_s / max(elapsed, 1e-9),
        p95_ms=dict(zip(("physics", "sdf", "whole_window"), (np.percentile(timecost, 95, axis=0) * 1000).tolist())),
        pulse_mm=pulse_mm,
        pulse_triggered=triggered,
    )
    rigid_part_ok = bool(np.linalg.norm(-target.sum(1) + other - total, axis=-1).max() < 1e-9)
    if smoke_limited or not hold.any():
        smoke_checks = dict(
            has_frames=len(ts) >= 1,
            finite_outputs=bool(np.isfinite(force).all() and np.isfinite(body).all()),
            both_pads_all_valid=bool(valid.all()),
            full_pad_residual_lt_50mN=peak < 0.05,
            no_tension=bool(force[:, :, 2].max() < 1e-8),
            rigid_force_partition=rigid_part_ok,
        )
        meta.update(
            smoke_checks=smoke_checks,
            smoke_passed=all(smoke_checks.values()),
            full_physical_acceptance=False,
            passed=False,
        )
    else:
        drift = float(1e3 * np.linalg.norm(np.ptp(objpose[hold, :3], axis=0)))
        lift = float(1e3 * (objpose[hold, 2].min() - objpose[0, 2]))
        balance = float(np.linalg.norm(-rebuilt[hold].sum(1).mean(0) - [0.0, 0.0, mg]) / mg)
        checks = dict(
            both_pads_all_valid=bool(valid.all()),
            full_pad_residual_lt_50mN=peak < 0.05,
            lift_over_30mm=lift > 30.0,
            hold_drift=drift < (2.0 if not pulse_mm else abs(pulse_mm) + 2.0),
            hold_balance=balance < 0.02,
            table_clear=bool(abs(floor[hold, 2]).max() < 0.01),
            other_support_clear=bool(np.linalg.norm(other[hold], axis=1).max() < 0.01),
            released_zero=bool(released.any() and abs(force[released]).max() < 1e-6),
            no_tension=bool(force[:, :, 2].max() < 1e-8),
            rigid_force_partition=rigid_part_ok,
        )
        full_ok = all(checks.values())
        meta.update(
            lift_min_mm=lift,
            hold_drift_mm=drift,
            hold_weight_error=balance,
            checks=checks,
            full_physical_acceptance=full_ok,
            passed=full_ok,
        )
    (out / "source.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def run_spring_balls(case_name: str, out: Path, steps: int = 0, assets_root: Path | str | None = None) -> dict:
    import mujoco as mj

    out = require_fresh_output(out)
    spec = CASES[case_name]
    m3025_dir = asset_dir("m3025", assets_root)
    dt = 0.0001
    model, solver, ctl, s0, s1, labs, bodies = _setup_m3025_cpu(case_name, springs=True, assets_root=assets_root)
    mm = solver.mj_model
    obj_bid = bodies["target_object"]
    hosts = [bodies[f"{k}_m3025"] for k in ("left", "right")]
    xy = np.asarray(json.loads((m3025_dir / "m3025.json").read_text(encoding="utf-8"))["positions_m"])[:, :2]
    chans = {labs[f"taxel_{j:03d}"]: j for j in range(154)}
    obj_gids = {labs[g["name"]] for g in spec["object_geoms"]}
    support_gid = labs["support"]
    total_steps = round(4.30 / dt) + 1
    end_steps = min(steps or total_steps, total_steps)
    smoke_limited = bool(steps and end_steps < total_steps)
    u = ctl.mujoco.ctrl.numpy().copy()
    rows = []

    for i in range(end_steps):
        t = i * dt
        c_frac = ramp(t, 0.35, 1.10) - ramp(t, 3.40, 3.85)
        u.flat[0] = spec["u_open"] + (spec["u_close"] - spec["u_open"]) * c_frac
        if t < 1.35:
            u_hoist = 0.0
        elif t < 2.05:
            u_hoist = spec["lift_m"] * ramp(t, 1.35, 2.05)
        elif t < 2.80:
            u_hoist = spec["lift_m"]
        elif t < 3.40:
            u_hoist = spec["lift_m"] + (spec["place_m"] - spec["lift_m"]) * ramp(t, 2.80, 3.40)
        else:
            u_hoist = spec["place_m"]
        u.flat[1] = u_hoist
        ctl.mujoco.ctrl.assign(u)
        if i % 50 == 0:
            q = s0.body_q.numpy().copy()
        s0.clear_forces()
        solver.step(s0, s1, ctl, None, dt)
        s0, s1 = s1, s0
        if i % 50:
            continue
        bases = Rotation.from_quat(q[hosts, 3:]).as_matrix()
        vec, other, allf, floor = np.zeros((154, 3)), np.zeros(3), np.zeros(3), np.zeros(3)
        for ic, c in enumerate(solver.mj_data.contact):
            g0, g1 = int(c.geom[0]), int(c.geom[1])
            in0, in1 = g0 in obj_gids, g1 in obj_gids
            if in0 == in1:
                continue
            other_g = g0 if in1 else g1
            raw = np.zeros(6)
            mj.mj_contactForce(mm, solver.mj_data, ic, raw)
            world = c.frame.reshape(3, 3).T @ raw[:3] * (1.0 if in1 else -1.0)
            allf += world
            if other_g in chans:
                j = chans[other_g]
                vec[j] -= world @ bases[j // 77]
            else:
                other += world
            if other_g == support_gid:
                floor += world
        phase = MP_PHASES[np.searchsorted(MP_BOUNDARIES, t, side="right")]
        rows.append((t, phase, q, bases, vec, other, allf, floor))

    t_arr, ph_arr, q_arr, R_arr, f_arr, oth_arr, all_arr, flr_arr = map(np.asarray, zip(*rows))
    out.mkdir(parents=True, exist_ok=True)
    obj_spec = dict(case_name=case_name, shape=spec["shape"], shape_zh=spec["shape_zh"], mass_kg=spec["mass_kg"], geoms=spec["object_geoms"], table_top_z_m=TABLE_TOP_Z, table_box_pos_m=[0.0, 0.0, 0.007], table_box_half_size_m=[0.10, 0.08, 0.007])
    np.savez_compressed(
        out / "signals.npz",
        time_s=t_arr,
        phase=ph_arr,
        pose_time_s=t_arr,
        basis_world=R_arr,
        force_uvn_N=f_arr,
        valid=np.isfinite(f_arr),
        body_pose_xyzw=q_arr,
        body_names=np.asarray(model.body_label),
        object_pose_xyzw=q_arr[:, obj_bid],
        object_mass_kg=spec["mass_kg"],
        object_shape=spec["shape"],
        object_spec_json=json.dumps(obj_spec),
        channel_id=np.arange(154),
        pad_index=np.arange(154) // 77,
        taxel_uv_m=np.tile(xy, (2, 1)),
        support_normal_force_N=flr_arr[:, 2],
        other_object_force_world_N=oth_arr,
        all_object_force_world_N=all_arr,
    )
    hold = ph_arr == "lift_hold"
    rel = ph_arr == "settle_released"
    mg = spec["mass_kg"] * G_ACC
    share = -np.einsum("tpi,tpji->tj", f_arr.reshape(len(t_arr), 2, 77, 3).sum(2), R_arr)
    closure = float(np.abs(share + oth_arr - all_arr).max())
    meta: dict[str, Any] = dict(
        case_name=case_name,
        title_zh=spec["title_zh"],
        asset="m3025",
        method="spring_balls",
        semantics="native",
        unit="N",
        force_side="on_sensor",
        compression_sign="negative_F_n",
        physical_calibration=False,
        channels=154,
        frames=len(t_arr),
        dt_s=dt,
        readout_Hz=200.0,
        steps_executed=end_steps,
        expected_steps=total_steps,
        simulated_s=end_steps * dt,
        full_duration_s=4.30,
        run_mode="smoke" if smoke_limited else "full",
        smoke_limited=smoke_limited,
        partition_error_N=closure,
    )
    if smoke_limited or not hold.any():
        smoke_checks = dict(
            has_frames=len(t_arr) >= 1,
            finite_outputs=bool(np.isfinite(f_arr).all() and np.isfinite(q_arr).all()),
            step_vector_closure=closure < 1e-5,
            no_tensile_normal_force=float(f_arr[:, :, 2].max()) <= 1e-9,
        )
        meta.update(
            smoke_checks=smoke_checks,
            smoke_passed=all(smoke_checks.values()),
            full_physical_acceptance=False,
            passed=False,
        )
    else:
        lift = float(q_arr[hold, obj_bid, 2].min() - q_arr[0, obj_bid, 2])
        drift = float(np.linalg.norm(np.ptp(q_arr[hold, obj_bid, :3], axis=0)))
        err_3d = float(np.linalg.norm(share[hold].mean(0) - [0.0, 0.0, mg]) / mg)
        shell_max = float(np.linalg.norm(oth_arr[hold], axis=1).max())
        table_max = float(np.abs(flr_arr[hold, 2]).max())
        rel_max = float(np.abs(f_arr[rel]).max()) if rel.any() else 0.0
        checks = dict(
            complete=bool(ph_arr[-1] == "settle_released"),
            airborne_ge_30mm=lift >= 0.030,
            stable_drift_lt_3mm=drift < 0.003,
            table_clear_hold=table_max < 0.01,
            shell_zero_hold=shell_max < 1e-4,
            no_tensile_normal_force=float(f_arr[:, :, 2].max()) <= 1e-9,
            balance_3d_lt_5pct=err_3d < 0.05,
            released_zero=rel_max < 0.005,
        )
        full_ok = all(checks.values())
        meta.update(hold_rise_m=lift, hold_drift_m=drift, hold_weight_error_relative=err_3d, checks=checks, full_physical_acceptance=full_ok, passed=full_ok)
    (out / "source.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def run_hydroelastic(case_name: str, out: Path, steps: int = 0, assets_root: Path | str | None = None) -> dict:
    import mujoco as mj
    import newton
    from newton.geometry import HydroelasticSDF

    out = require_fresh_output(out)
    spec = CASES[case_name]
    m3025_dir = asset_dir("m3025", assets_root)
    dt, dt_n, voxel, damping_time, mu, kh = 0.0005, 10, 0.0003, 0.002, 0.8, 1e10
    src = ET.fromstring(build_scene_xml(case_name, springs=False, assets_root=assets_root))
    src.find("option").set("timestep", f"{dt:.6g}")

    jcfg = json.loads((m3025_dir / "m3025.json").read_text(encoding="utf-8"))
    pts = np.asarray(jcfg["positions_m"], dtype=np.float64)
    pad_nodes, pad_faces = load_obj_triangles(m3025_dir / "mujoco/converted_meshes/collision_convex_hull.obj")
    regions = []
    for k, side in enumerate(("left", "right")):
        name = f"{side}_m3025"
        g = src.find(f".//geom[@name='{name}_contact']")
        if g is not None:
            g.set("contype", "0")
            g.set("conaffinity", "0")
        regions.append(Region(name, pts, np.tile(np.eye(3), (77, 1, 1)), pts[:, :2], pad_nodes, pad_faces, np.arange(77) + 77 * k))

    xml_str = ET.tostring(src, encoding="unicode")
    reference = mj.MjModel.from_xml_string(xml_str)
    initial = np.load(m3025_dir / "initial_qpos.npy").copy()
    ref_d = mj.MjData(reference)
    ref_d.qpos[:] = initial
    obj_jadr = reference.jnt_qposadr[mj.mj_name2id(reference, mj.mjtObj.mjOBJ_JOINT, "free_object")]
    ref_d.qpos[obj_jadr : obj_jadr + 3] = [0.0, 0.5, 0.2]
    ref_d.ctrl[0] = float(spec["u_open"])
    ref_d.ctrl[1] = 0.0
    for _ in range(3000):
        mj.mj_step(reference, ref_d)
    initial_open = ref_d.qpos.copy()

    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    newton.solvers.SolverMuJoCo.register_custom_attributes(b)
    b.add_mjcf(xml_str, collapse_fixed_joints=False, parse_visuals=False, parse_sites=True, ctrl_direct=True)
    joints = {n.split("/")[-1]: j for j, n in enumerate(b.joint_label)}
    for j in range(reference.njnt):
        name = mj.mj_id2name(reference, mj.mjtObj.mjOBJ_JOINT, j)
        if name in joints and name != "free_object":
            b.joint_q[b.joint_q_start[joints[name]]] = initial_open[reference.jnt_qposadr[j]]

    bodies = {n.split("/")[-1]: j for j, n in enumerate(b.body_label)}
    obj = bodies["target_object"]
    sids = {n.split("/")[-1]: i for i, n in enumerate(b.shape_label)}
    old_loads = [sids[g["name"]] for g in spec["object_geoms"]]
    old_load_set = set(old_loads)
    support_sid = sids["support"]
    original_count = b.shape_count
    native_geom = [mj.mj_name2id(reference, mj.mjtObj.mjOBJ_GEOM, label.split("/")[-1]) for label in b.shape_label]
    for i, gi in enumerate(native_geom):
        if gi < 0:
            continue
        for j, gj in enumerate(native_geom[:i]):
            if gj >= 0 and not ((reference.geom_contype[gi] & reference.geom_conaffinity[gj]) or (reference.geom_contype[gj] & reference.geom_conaffinity[gi])):
                b.add_shape_collision_filter_pair(i, j)
    for j in range(original_count):
        b.shape_gap[j] = 0.0
        b.shape_margin[j] = 0.0
        for k in range(j):
            if (j not in old_load_set and k not in old_load_set) or (j in old_load_set and k in old_load_set):
                b.add_shape_collision_filter_pair(j, k)
        if j not in old_load_set and j != support_sid:
            for ol in old_loads:
                b.add_shape_collision_filter_pair(j, ol)

    common = dict(mu=mu, density=0.0, gap=0.0, margin=0.0, kh=kh, is_hydroelastic=True, has_particle_collision=False)
    pads = []
    for i, p in enumerate(regions):
        mesh = newton.Mesh(p.verts.astype(np.float32), p.faces.astype(np.int32).ravel(), compute_inertia=False)
        mesh.build_sdf(target_voxel_size=voxel, narrow_band_range=(-0.002, 0.002))
        sid = b.add_shape_mesh(bodies[p.body], mesh=mesh, cfg=b.ShapeConfig(**common), label=f"hydro_pad_{i}")
        for j in range(sid):
            b.add_shape_collision_filter_pair(sid, j)
        pads.append(sid)

    obj_verts, obj_faces = build_watertight_object_mesh(spec)
    obj_mesh = newton.Mesh(obj_verts.astype(np.float32), obj_faces.astype(np.int32).ravel(), compute_inertia=False)
    obj_mesh.build_sdf(target_voxel_size=voxel, narrow_band_range=(-0.002, 0.002))
    hydro_load = b.add_shape_mesh(obj, mesh=obj_mesh, cfg=b.ShapeConfig(**common), label="hydro_load")
    for j in range(hydro_load):
        if j not in pads:
            b.add_shape_collision_filter_pair(hydro_load, j)

    model = b.finalize(device="cuda:0")
    s0, s1 = model.state(), model.state()
    ctl = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    maxcontacts = 8192
    hydro_cfg = HydroelasticSDF.Config(output_contact_surface=True, reduce_contacts=False, anchor_contact=False, moment_matching=False, pre_prune_contacts=False, mc_edge_clamp_min=0.02, buffer_fraction=1.0, buffer_mult_iso=4, buffer_mult_contact=4)
    pipe = newton.CollisionPipeline(model, rigid_contact_max=maxcontacts, reduce_contacts=False, sdf_hydroelastic_config=hydro_cfg)
    contacts = pipe.contacts()
    solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=False, use_mujoco_contacts=False, integrator="implicitfast", cone="elliptic", impratio=100.0, iterations=80, nconmax=maxcontacts, njmax=maxcontacts * 4, skip_visual_only_geoms=False)
    install_hydro_runtime(solver, contacts, pipe, damping_time, dt_s=dt, tangent_law="implicit_velocity")

    if solver.newton_shape_to_mjc_geom is None:
        solver._create_inverse_shape_mapping()
    gm = solver.newton_shape_to_mjc_geom.numpy().ravel()
    pad_geom = gm[pads]
    object_geom = np.array([gm[hydro_load]] + [gm[ol] for ol in old_loads], dtype=int)
    support_geom = int(gm[support_sid])
    mm = solver.mj_model
    for attr in ("actuator_gainprm", "actuator_biasprm"):
        raw_val = getattr(reference, attr)
        getattr(mm, attr)[:] = raw_val
        dev_val = getattr(solver.mjw_model, attr)
        arr = dev_val.numpy()
        arr[...] = raw_val
        dev_val.assign(arr)
    original_sites = {site.get("name"): np.fromstring(site.get("pos", "0 0 0"), sep=" ") for site in src.iter("site")}
    for row, conn in enumerate(src.find("equality").findall("connect")):
        for side in range(2):
            mm.eq_data[row, 3 * side : 3 * side + 3] = original_sites[conn.get(f"site{side + 1}")]
    dev_eq = solver.mjw_model.eq_data
    eq_arr = dev_eq.numpy()
    eq_arr[...] = mm.eq_data
    dev_eq.assign(eq_arr)

    hosts = [bodies[f"{side}_m3025"] for side in ("left", "right")]
    cos_limit = mu / np.sqrt(1.0 + mu * mu) + 1e-6
    total_steps = round(4.30 / dt) + 1
    end_steps = min(steps or total_steps, total_steps)
    smoke_limited = bool(steps and end_steps < total_steps)
    u = ctl.mujoco.ctrl.numpy().copy()
    rows = []
    max_substep_res = 0.0
    in_window = 0

    for i in range(end_steps):
        t = i * dt
        c_frac = ramp(t, 0.35, 1.10) - ramp(t, 3.40, 3.85)
        u.flat[0] = spec["u_open"] + (spec["u_close"] - spec["u_open"]) * c_frac
        if t < 1.35:
            u_hoist = 0.0
        elif t < 2.05:
            u_hoist = spec["lift_m"] * ramp(t, 1.35, 2.05)
        elif t < 2.80:
            u_hoist = spec["lift_m"]
        elif t < 3.40:
            u_hoist = spec["lift_m"] + (spec["place_m"] - spec["lift_m"]) * ramp(t, 2.80, 3.40)
        else:
            u_hoist = spec["place_m"]
        u.flat[1] = u_hoist
        ctl.mujoco.ctrl.assign(u)
        q = s0.body_q.numpy().copy()
        s0.clear_forces()
        pipe.collide(s0, contacts)
        solver.step(s0, s1, ctl, contacts, dt)
        s0, s1 = s1, s0

        ff = np.zeros((154, 3))
        outside = np.zeros((2, 3))
        raw = contact_array(solver)
        g = raw[:, :2].astype(int)
        forces = np.einsum("nk,nkj->nj", raw[:, 15:18], raw[:, 6:15].reshape(-1, 3, 3))
        obj_side = np.isin(g, object_geom)
        target = obj_side.any(1)
        on_obj = np.where(obj_side[:, 1], 1.0, -1.0)[:, None] * forces
        allf = on_obj[target].sum(0) if target.any() else np.zeros(3)
        other = on_obj[target & ~np.isin(g, pad_geom).any(1)].sum(0) if (target & ~np.isin(g, pad_geom).any(1)).any() else np.zeros(3)
        floor = on_obj[target & (g == support_geom).any(1)].sum(0) if (target & (g == support_geom).any(1)).any() else np.zeros(3)
        sf = pipe.hydroelastic_sdf.get_contact_surface()
        n_face = int(sf.face_contact_count.numpy()[0])
        bases = Rotation.from_quat(q[hosts, 3:]).as_matrix()
        if n_face:
            tri = sf.contact_surface_point[: 3 * n_face].numpy().reshape(n_face, 3, 3)
            tree = cKDTree(tri.mean(1))
            for k, p in enumerate(regions):
                sel = np.flatnonzero((g == pad_geom[k]).any(1) & target & (raw[:, 15] > 0))
                if not len(sel):
                    continue
                dist, ix = tree.query(raw[sel, 3:6])
                if max(dist) > 1e-5 or len(np.unique(ix)) < len(sel):
                    raise ValueError("face association failed")
                local_tri = (tri[ix].astype(np.float64) - q[hosts[k], :3]) @ bases[k]
                inward = (raw[sel, 6:9] * np.where(g[sel, 1] == pad_geom[k], 1.0, -1.0)[:, None]) @ bases[k]
                outside[k] = p.distribute(local_tri, -on_obj[sel], ff, inward, cos_limit)
        max_substep_res = max(max_substep_res, float(np.max(np.abs(other - ff.sum(0) - outside.sum(0) - allf))))
        off = i % dt_n
        if off == 0:
            w_start = t
            win_target = min(dt_n, end_steps - i)
            imp_ff, imp_other, imp_all, imp_floor, imp_out = np.zeros_like(ff), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros((2, 3))
            in_window = 0
            mid_q, mid_bases = q.copy(), bases.copy()
        if off == win_target // 2:
            mid_q, mid_bases = q.copy(), bases.copy()
        imp_ff += ff
        imp_other += other
        imp_all += allf
        imp_floor += floor
        imp_out += outside
        in_window += 1
        flush_partial = bool(i == end_steps - 1 and (not rows or smoke_limited))
        if off + 1 < dt_n and not flush_partial:
            continue
        ff, other, allf, floor, outside = imp_ff / float(in_window), imp_other / float(in_window), imp_all / float(in_window), imp_floor / float(in_window), imp_out / float(in_window)
        w_end = w_start + in_window * dt
        t_out = w_start + (dt_n // 2) * dt if in_window == dt_n else 0.5 * (w_start + w_end)
        q_out, bases_out = mid_q, mid_bases
        n_sub = in_window
        in_window = 0
        vec = np.zeros((154, 3))
        for k in range(2):
            vec[77 * k : 77 * (k + 1)] = ff[77 * k : 77 * (k + 1)] @ bases_out[k]
        phase = MP_PHASES[np.searchsorted(MP_BOUNDARIES, t_out, side="right")]
        rows.append((t_out, w_start, w_end, n_sub, phase, q_out, bases_out, vec, other, allf, floor, outside))

    t_arr, ts_arr, te_arr, nsub_arr, ph_arr, q_arr, R_arr, f_arr, oth_arr, all_arr, flr_arr, out_arr = map(np.asarray, zip(*rows))
    out.mkdir(parents=True, exist_ok=True)
    obj_spec = dict(case_name=case_name, shape=spec["shape"], shape_zh=spec["shape_zh"], mass_kg=spec["mass_kg"], geoms=spec["object_geoms"], table_top_z_m=TABLE_TOP_Z, table_box_pos_m=[0.0, 0.0, 0.007], table_box_half_size_m=[0.10, 0.08, 0.007])
    np.savez_compressed(
        out / "signals.npz",
        force_window_start_s=ts_arr,
        force_window_end_s=te_arr,
        force_window_substeps=nsub_arr.astype(np.int16),
        time_s=t_arr,
        phase=ph_arr,
        pose_time_s=t_arr,
        basis_world=R_arr,
        force_uvn_N=f_arr,
        valid=np.isfinite(f_arr),
        body_pose_xyzw=q_arr,
        body_names=np.asarray(model.body_label),
        object_pose_xyzw=q_arr[:, obj],
        object_mass_kg=spec["mass_kg"],
        object_shape=spec["shape"],
        object_spec_json=json.dumps(obj_spec),
        channel_id=np.arange(154),
        pad_index=np.arange(154) // 77,
        taxel_uv_m=np.tile(pts[:, :2], (2, 1)),
        support_normal_force_N=flr_arr[:, 2],
        other_object_force_world_N=oth_arr,
        all_object_force_world_N=all_arr,
        outside_force_world_N=out_arr,
    )
    hold = ph_arr == "lift_hold"
    mg = spec["mass_kg"] * G_ACC
    pad_on_obj = -np.einsum("tpi,tpji->tj", f_arr.reshape(len(t_arr), 2, 77, 3).sum(2), R_arr)
    closure = float(np.max(np.abs(oth_arr + pad_on_obj - out_arr.sum(1) - all_arr)))
    meta: dict[str, Any] = dict(
        case_name=case_name,
        title_zh=spec["title_zh"],
        asset="m3025",
        method="hydroelastic",
        semantics="native",
        unit="N",
        force_side="on_sensor",
        compression_sign="negative_F_n",
        physical_calibration=False,
        channels=154,
        frames=len(t_arr),
        dt_s=dt,
        readout_Hz=200.0,
        steps_executed=end_steps,
        expected_steps=total_steps,
        simulated_s=end_steps * dt,
        full_duration_s=4.30,
        run_mode="smoke" if smoke_limited else "full",
        smoke_limited=smoke_limited,
        partition_error_N=closure,
        max_substep_world_residual_N=max_substep_res,
    )
    if smoke_limited or not hold.any():
        smoke_checks = dict(
            has_frames=len(t_arr) >= 1,
            finite_outputs=bool(np.isfinite(f_arr).all() and np.isfinite(q_arr).all()),
            closure_lt_1e4=closure < 1e-4,
            substep_residual_lt_1e4=max_substep_res < 1e-4,
            no_tensile_normal_force=float(f_arr[:, :, 2].max()) <= 1e-9,
        )
        meta.update(
            smoke_checks=smoke_checks,
            smoke_passed=all(smoke_checks.values()),
            full_physical_acceptance=False,
            passed=False,
        )
    else:
        lift = float(q_arr[hold, obj, 2].min() - q_arr[0, obj, 2])
        drift = float(np.linalg.norm(np.ptp(q_arr[hold, obj, :3], axis=0)))
        err_3d = float(np.linalg.norm(pad_on_obj[hold].mean(0) - [0.0, 0.0, mg]) / mg)
        checks = dict(
            complete=bool(ph_arr[-1] == "settle_released"),
            airborne_ge_30mm=lift >= 0.030,
            stable_drift_lt_3mm=drift < 0.003,
            balance_3d_lt_5pct=err_3d < 0.05,
            closure_lt_1e4=closure < 1e-4,
            no_tensile_normal_force=float(f_arr[:, :, 2].max()) <= 1e-9,
        )
        full_ok = all(checks.values())
        meta.update(hold_rise_m=lift, hold_drift_m=drift, hold_weight_error_relative=err_3d, checks=checks, full_physical_acceptance=full_ok, passed=full_ok)
    (out / "source.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def run(method: str, case_name: str, out: Path, pulse_mm: float = 0.0, contact_profile: str | None = None, steps: int = 0, assets_root: Path | str | None = None) -> dict:
    if case_name not in CASES:
        raise KeyError(f"Unknown multipose case '{case_name}'; expected one of {list(CASES)}")
    if method == "online_sdf":
        return run_online_sdf(case_name, out, pulse_mm=pulse_mm, contact_profile=contact_profile, steps=steps, assets_root=assets_root)
    if method == "spring_balls":
        return run_spring_balls(case_name, out, steps=steps, assets_root=assets_root)
    if method == "hydroelastic":
        return run_hydroelastic(case_name, out, steps=steps, assets_root=assets_root)
    raise ValueError(f"Unsupported method '{method}'; expected online_sdf, hydroelastic, or spring_balls")
