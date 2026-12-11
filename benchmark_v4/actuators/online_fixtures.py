"""Independent plain-rigid Newton CPU fixtures for online CAD-SDF across all 6 actuators."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from benchmark_v4.actuators.hydro_articulated import fixture
from benchmark_v4.actuators.o10_surface import O10Pad, load_o10_config
from benchmark_v4.actuators.paths import asset_dir
from benchmark_v4.actuators.runtime import Region
from benchmark_v4.actuators.sdf_math import pad_quadrature_layouts
from benchmark_v4.actuators.spring_m3025 import ramp

PHASES = ["preclose", "close", "grip_hold", "lift", "lift_hold", "place", "release", "settle_released"]


def prepare_surface(region: Region, tri: np.ndarray) -> Region:
    samples = []
    cell_areas = []
    for facet in tri:
        a, b, c = facet
        area = float(0.5 * np.linalg.norm(np.cross(b - a, c - a)))
        if area < 1e-17:
            continue
        n = max(1, min(48, int(np.ceil(np.sqrt(area) / 0.00016))))
        j, k = np.tril_indices(n)
        l = j - k
        uv = [np.c_[k + 1 / 3, l + 1 / 3]]
        if n > 1:
            j, k = np.tril_indices(n - 1)
            uv.append(np.c_[k + 2 / 3, j - k + 2 / 3])
        uv_arr = np.concatenate(uv) / n
        samples.append(a + uv_arr[:, 0, None] * (b - a) + uv_arr[:, 1, None] * (c - a))
        cell_areas.append(np.full(len(uv_arr), area / n**2))
    pts = np.concatenate(samples)
    area_arr = np.concatenate(cell_areas)
    region.vertices = np.ascontiguousarray(tri.reshape(-1, 3))
    region.v_area = np.repeat(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 6.0, 3)
    region.v_owner = region.tree.query(region.vertices)[1]
    region.samples = np.ascontiguousarray(pts)
    region.areas = area_arr
    region.owner = region.tree.query(pts)[1]
    region.front = tri
    return region


def visible(region: Region) -> np.ndarray:
    tri = region.verts[region.faces]
    av = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ctr = tri.mean(axis=1)
    near = region.tree.query(ctr)[1]
    if region.body.endswith("_m3025"):
        av *= np.sign(((ctr - region.verts.mean(0)) * av).sum(1))[:, None]
    return tri[(av * region.bases[near, :, 2]).sum(1) > 0.25 * np.linalg.norm(av, axis=1)]


def compile_cpu(b):
    import newton

    model = b.finalize(device="cpu")
    solver = newton.solvers.SolverMuJoCo(
        model,
        use_mujoco_cpu=True,
        use_mujoco_contacts=True,
        integrator="implicitfast",
        cone="elliptic",
        iterations=100,
        impratio=30.0,
        skip_visual_only_geoms=True,
    )
    s0, s1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    return SimpleNamespace(model=model, solver=solver, s0=s0, s1=s1, ctl=model.control())


def geometry_ids(w) -> dict[str, int]:
    if w.solver.newton_shape_to_mjc_geom is None:
        w.solver._create_inverse_shape_mapping()
    return {name: int(g) for name, g in zip(w.model.shape_label, w.solver.newton_shape_to_mjc_geom.numpy().ravel()) if g >= 0}


def refresh_masks(mm) -> None:
    for i in range(mm.nbody):
        mask = mm.geom_bodyid == i
        mm.body_contype[i] = np.bitwise_or.reduce(mm.geom_contype[mask], initial=0)
        mm.body_conaffinity[i] = np.bitwise_or.reduce(mm.geom_conaffinity[mask], initial=0)


def articulated(asset: str, assets_root: Path | str | None = None):
    import mujoco as mj
    import newton

    src, regions, motion, (obj, load, r, h), duration, bounds = fixture(asset, assets_root)
    if asset == "m3025":
        for s in ("left", "right"):
            g = src.find(f".//geom[@name='{s}_m3025_contact']")
            g.set("contype", "2")
            g.set("conaffinity", "1")
    xml = ET.tostring(src, encoding="unicode")
    ref = mj.MjModel.from_xml_string(xml)
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    newton.solvers.SolverMuJoCo.register_custom_attributes(b)
    kwargs = dict(visual_classes=("xhand_visual",), collider_classes=("xhand_collision",)) if asset == "xhand1" else {}
    b.add_mjcf(xml, collapse_fixed_joints=False, parse_visuals=False, parse_sites=asset == "m3025", ctrl_direct=True, **kwargs)
    joints = {n.split("/")[-1]: j for j, n in enumerate(b.joint_label)}
    bodies = {n.split("/")[-1]: j for j, n in enumerate(b.body_label)}
    if asset in ("m3025", "leap_uskin"):
        initial = (
            np.load(asset_dir("m3025", assets_root) / "initial_qpos.npy")
            if asset == "m3025"
            else np.load(asset_dir("leap_uskin", assets_root) / "layout_motion.npz")["q0"]
        )
        for j in range(ref.njnt):
            name = mj.mj_id2name(ref, mj.mjtObj.mjOBJ_JOINT, j)
            adr = ref.jnt_qposadr[j]
            if name in joints and not name.startswith("free_") and adr < len(initial):
                b.joint_q[b.joint_q_start[joints[name]]] = initial[adr]
    else:
        for e, val in zip(src.find("actuator"), motion(0.0)):
            b.joint_q[b.joint_q_start[joints[e.get("joint")]]] = val

    for i, p in enumerate(regions):
        prepare_surface(p, visible(p))
        if asset == "m3025":
            continue
        mesh = newton.Mesh(p.verts, p.faces.astype(np.int32).ravel(), compute_inertia=False)
        b.add_shape_mesh(bodies[p.body], mesh=mesh, cfg=b.ShapeConfig(density=0.0, gap=0.0, margin=0.0, mu=0.8), label=f"pad_{i}")

    w = compile_cpu(b)
    mm = w.solver.mj_model
    labs = {n.split("/")[-1]: i for n, i in geometry_ids(w).items()}
    for name, i in labs.items():
        j = mj.mj_name2id(ref, mj.mjtObj.mjOBJ_GEOM, name)
        if j >= 0:
            mm.geom_contype[i] = ref.geom_contype[j]
            mm.geom_conaffinity[i] = ref.geom_conaffinity[j]
    mm.actuator_gainprm[:] = ref.actuator_gainprm
    mm.actuator_biasprm[:] = ref.actuator_biasprm
    if asset == "m3025":
        sites = {x.get("name"): np.fromstring(x.get("pos", "0 0 0"), sep=" ") for x in src.iter("site")}
        for row, c in enumerate(src.find("equality").findall("connect")):
            for k in range(2):
                mm.eq_data[row, 3 * k : 3 * k + 3] = sites[c.get(f"site{k + 1}")]
        w.pads = [labs[f"{x}_m3025_contact"] for x in ("left", "right")]
    else:
        w.pads = [labs[f"pad_{i}"] for i in range(len(regions))]
        mm.geom_contype[w.pads] = 16
        mm.geom_conaffinity[w.pads] = 0
        mm.geom_conaffinity[labs[load]] |= 16
    refresh_masks(mm)
    w.regions = regions
    w.load = labs[load]
    w.floors = {labs[n] for n in ("support", "floor", "table") if n in labs}
    w.radius = r
    w.half = h
    w.duration = duration
    w.obj = bodies[obj]
    w.mass = float(mm.body_mass[mm.geom_bodyid[w.load]])
    w.phase = lambda t: PHASES[np.searchsorted(bounds, t, side="right")] if bounds is not None else ("palm_hold" if t >= duration - 0.5 else "close")
    u = w.ctl.mujoco.ctrl.numpy().copy()
    latched = False
    fingers = np.array([p.body != "palm" for p in regions])

    def control(t, force):
        nonlocal latched
        if asset == "leap_uskin" and force[fingers].sum() >= 2 * w.mass * 9.81 / 0.8:
            latched = True
        if latched:
            return
        u[:] = motion(t)
        w.ctl.mujoco.ctrl.assign(u)

    w.control = control
    return w


def tesollo(assets_root: Path | str | None = None):
    import newton
    from pxr import Usd
    import warp as wp

    folder = asset_dir("tesollo_dex01", assets_root)
    init = np.load(folder / "initial.npz")
    layout = np.load(folder / "dex01_layout_740.npz")
    axes = np.load(folder / "site_basis.npy")
    plan = np.load(folder / "dex_grasp_plan.npz")["q"]
    xyz = layout["local_pos_m"]
    uv = layout["layout_uv"]
    nn = len(xyz)
    stage = Usd.Stage.Open(str(folder / "physics.usdc"))
    root = "/World/envs/env_0/Robot"
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    b.add_usd(stage, root_path=root, collapse_fixed_joints=False, load_visual_shapes=False)
    joints = {n.split("/")[-1]: i for i, n in enumerate(b.joint_label)}
    dofs = []
    for k in range(5):
        for j in range(4):
            jid = joints[f"rj_dg_{k + 1}_{j + 1}"]
            idx = b.joint_qd_start[jid]
            dofs.append(idx)
            b.joint_q[b.joint_q_start[jid]] = float(init["q0"][4 * k + j])
            b.joint_target_ke[idx] = 18.0
            b.joint_target_kd[idx] = 0.65
    center = init["center"]
    half = 0.019
    r = 0.016
    mass = 0.035
    mat = b.ShapeConfig(density=0.0, gap=0.0, margin=0.0, mu=0.8)
    b.add_shape_box(-1, xform=wp.transform(center - [0, 0, half + 0.009], wp.quat_identity()), hx=0.009, hy=0.009, hz=0.009, cfg=mat, label="stand")
    obj = b.add_body(xform=wp.transform(center, wp.quat(*Rotation.from_matrix(init["object_rotation"]).as_quat())), label="free_cylinder")
    b.add_shape_cylinder(obj, radius=r, half_height=half, cfg=b.ShapeConfig(density=mass / (2 * np.pi * r * r * half), gap=0.0, margin=0.0, mu=0.8), label="cylinder_rigid")
    w = compile_cpu(b)
    mm = w.solver.mj_model
    labs = geometry_ids(w)
    w.regions = []
    w.pads = []
    for k, (name, points, area, owners, _) in enumerate(pad_quadrature_layouts("tesollo_dex01", folder)):
        p = Region(name, xyz, axes, (uv - uv.mean(0)) * 0.001, xyz, None, np.arange(nn) + nn * k)
        p.samples = points
        p.areas = area
        p.owner = owners
        p.vertices = xyz
        p.v_area = np.bincount(owners, weights=area, minlength=nn)
        p.v_owner = np.arange(nn)
        w.regions.append(p)
        w.pads.append(next(g for n, g in labs.items() if n.endswith("/" + name + "/collision")))
    w.load = labs["cylinder_rigid"]
    w.floors = {labs["stand"]}
    mm.geom_contype[w.pads] = 16
    mm.geom_conaffinity[w.pads] = 0
    mm.geom_conaffinity[w.load] |= 16
    refresh_masks(mm)
    mm.geom_solref[w.pads + [w.load, *w.floors]] = [0.004, 1.0]
    mm.geom_solimp[w.pads + [w.load, *w.floors]] = [0.95, 0.99, 0.0003, 0.5, 2.0]
    mm.opt.impratio = 100.0
    mm.opt.noslip_iterations = 4
    mm.geom_condim[w.pads + [w.load]] = 4
    w.obj = obj
    w.duration = 4.6
    w.mass = mass
    w.half = half
    w.radius = r
    w.pixels = np.tile(uv, (5, 1))
    w.phase = lambda t: PHASES[np.searchsorted([0.25, 1.25, 1.45, 2.15, 2.92, 3.6, 4.3], t, side="right")]
    u = w.ctl.joint_target_pos.numpy().copy()

    def control(t, force):
        close = ramp(t, 0.25, 1.25) - ramp(t, 3.60, 4.30)
        lift = ramp(t, 1.45, 2.15) - ramp(t, 2.92, 3.52)
        u[dofs] = (plan[0] + (plan[1] - plan[0]) * close + (plan[2] - plan[1]) * lift).ravel()
        w.ctl.joint_target_pos.assign(u)

    w.control = control
    return w


def o10(assets_root: Path | str | None = None):
    import mujoco as mj
    import newton
    from pxr import Usd, UsdPhysics

    folder = asset_dir("o10", assets_root)
    c, hand, scene = load_o10_config(folder, "cylinder")
    ctrl = c["controller"]
    stage = Usd.Stage.Open(str(scene))
    stage.SetEditTarget(stage.GetSessionLayer())
    for prim in [p.GetPath() for p in stage.Traverse() if p.GetName().startswith(("Taxel_", "spring_"))]:
        stage.GetPrimAtPath(prim).SetActive(False)
    UsdPhysics.Joint(stage.GetPrimAtPath("/World/WristSlide")).GetExcludeFromArticulationAttr().Set(False)
    stage.GetPrimAtPath("/World/Floor").SetActive(False)
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    b.add_usd(stage, load_visual_shapes=False)
    b.add_ground_plane(cfg=b.ShapeConfig(density=0.0, mu=1.0, margin=0.0, gap=0.0), label="table_surface")
    bodies = {n.split("/")[-1]: i for i, n in enumerate(b.body_label)}
    lookup = {n: i for i, n in enumerate(b.body_label)}
    for n, i in lookup.items():
        rel = stage.GetPrimAtPath(n).GetRelationship("physics:filteredPairs")
        for other in rel.GetTargets() if rel else ():
            if str(other) in lookup:
                for a in b.body_shapes[i]:
                    for d in b.body_shapes[lookup[str(other)]]:
                        b.add_shape_collision_filter_pair(a, d)
    joints = {n.split("/")[-1]: i for i, n in enumerate(b.joint_label)}
    refs = hand["controls"]

    def targets(cmd):
        ret = {name: cmd[key] for key, name in refs["ACTIVE_JOINT"].items()}
        ret.update({name: cmd[key] * ratio for name, (key, ratio) in refs["COUPLED"].items()})
        return ret

    for name, val in targets(c["initial_active"]).items():
        b.joint_q[b.joint_q_start[joints[name]]] = val
    regions = []
    obj_shapes = set(b.body_shapes[bodies["Object"]])
    for i, sc in enumerate(hand["surfaces"]):
        pad = O10Pad(sc)
        host = bodies[pad.parent]
        tri = pad.top[pad.faces]
        sites = np.array([np.asarray(x["position"]) + x["radius"] * np.asarray(x["normal"]) for x in sc["balls"]])
        uv = np.array([x["display_xy"] for x in sc["balls"]])
        p = Region(pad.parent, sites, np.tile(pad.basis, (len(sites), 1, 1)), uv, pad.mesh_vertices, pad.mesh_faces, np.arange(pad.count) + pad.offset)
        prepare_surface(p, tri)
        regions.append(p)
        groups = range(pad.count) if pad.parent == "palm" else [None]
        for group in groups:
            if group is None:
                verts, faces = pad.mesh_vertices, pad.mesh_faces
            else:
                top = pad.top[np.unique(pad.faces[pad.owner == group])]
                thickness = float(np.linalg.norm(pad.mesh_vertices[len(pad.top)] - pad.top[0]))
                verts = np.vstack((top, top - thickness * pad.basis[:, 2]))
                hull = ConvexHull(verts)
                faces = hull.simplices.copy()
                flip = (np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]]) * hull.equations[:, :3]).sum(1) < 0
                faces[flip] = faces[flip, ::-1]
            mesh = newton.Mesh(verts, faces.astype(np.int32).ravel(), compute_inertia=False)
            sid = b.add_shape_mesh(host, mesh=mesh, cfg=b.ShapeConfig(density=0.0, mu=1.0, margin=0.0, gap=0.0), label=f"online_pad_{i}_{group}")
            for other in range(sid):
                if other not in obj_shapes:
                    b.add_shape_collision_filter_pair(sid, other)

    w = compile_cpu(b)
    labs = geometry_ids(w)
    mm = w.solver.mj_model
    w.geom_pad_map = {g: int(name.split("_")[2]) for name, g in labs.items() if name.startswith("online_pad_")}
    w.pads = [next(g for g, k in w.geom_pad_map.items() if k == i) for i in range(len(regions))]
    w.load = labs["/World/Object/shape"]
    w.floors = {labs["table_surface"]}
    pad_geoms = list(w.geom_pad_map)
    mm.geom_contype[pad_geoms] = 16
    mm.geom_conaffinity[pad_geoms] = 0
    mm.geom_conaffinity[w.load] |= 16
    refresh_masks(mm)
    w.front_cos = 1.0 / np.sqrt(2.0) + 1e-6
    w.dt = 0.0001
    mm.geom_solref[pad_geoms + [w.load, *w.floors]] = [0.009, 1.0]
    mm.geom_solimp[pad_geoms + [w.load, *w.floors]] = [0.45, 0.94, 0.0005, 0.5, 2.0]
    mm.opt.impratio = 100.0
    mm.opt.noslip_iterations = 4
    w.mass = float(c["object"]["mass"])
    w.half = float(c["object"]["height"]) / 2.0
    w.radius = float(c["object"]["radius"])
    w.obj = bodies["Object"]
    w.regions = regions
    durations = [d for _, d in c["segments"]]
    ends = np.cumsum(durations)
    labels = [n for n, _ in c["segments"]]
    w.duration = float(ends[-1])
    w.phase = lambda t: labels[min(int(np.searchsorted(ends, t, side="right")), len(labels) - 1)]

    pre = c["pregrasp"]
    initial = c["initial_active"]
    keys = ctrl["finger_inputs"]
    angles = np.array([pre[k] for k in keys], dtype=np.float64)
    cmd = initial.copy()
    clear = pre.copy()
    filtered = np.zeros(5)
    for k in keys:
        clear[k] = max(initial[k], pre[k] - 0.005 / c["gap_slope_m_per_rad"][k])
    u = w.ctl.joint_target_pos.numpy().copy()
    last = None
    start = cmd.copy()
    wrist = 0.0
    start_z = 0.0
    table_latched = False

    def control(t, loads):
        nonlocal last, start, wrist, cmd, angles, filtered, start_z, table_latched
        idx = min(int(np.searchsorted(ends, t, side="right")), len(labels) - 1)
        phase = labels[idx]
        if phase == "release" and last != phase:
            actuators = np.flatnonzero(mm.jnt_type[mm.actuator_trnid[:, 0]] == mj.mjtJoint.mjJNT_HINGE)
            hinges = mm.actuator_trnid[actuators, 0]
            mm.actuator_gainprm[actuators, 0] = 8.0
            mm.actuator_biasprm[actuators, 1] = -8.0
            mm.actuator_biasprm[actuators, 2] = -0.12
            mm.jnt_actfrcrange[hinges] = [-0.28, 0.28]
        if last != phase:
            start = cmd.copy()
            start_z = wrist
            last = phase
        s = ramp(t, ends[idx] - durations[idx], ends[idx])
        filtered = 0.75 * filtered + 0.25 * loads[:5]
        if phase == "preclose":
            cmd = {k: initial[k] + s * (pre[k] - initial[k]) for k in initial}
        elif phase in ("close", "grip_hold"):
            rate = np.clip(0.35 * ctrl["gain_rad_per_N_s"] * (np.array(ctrl["region_targets_N"]) * 1.45 - filtered), *ctrl["speed_limit_rad_s"])
            rate = np.where(loads[:5] < 0.1, [min(ctrl["speed_limit_rad_s"][1], ctrl["approach_speed_m_s"] / c["gap_slope_m_per_rad"][k]) for k in keys], rate)
            if phase == "grip_hold":
                rate *= float(np.clip((ends[idx] - t) / (0.25 * durations[idx]), 0.0, 1.0))
            angles = np.clip(angles + 0.005 * rate, ctrl["active_lower_rad"], ctrl["active_upper_rad"])
            cmd.update(zip(keys, angles))
        elif phase == "release":
            cmd = {k: start[k] + s * (clear[k] - start[k]) for k in start}
        elif phase == "retreat":
            opening = ramp(t, ends[idx] - 0.6 * durations[idx], ends[idx])
            cmd = {k: clear[k] + opening * (initial[k] - clear[k]) for k in initial}
        elif phase == "settle_released":
            cmd = initial.copy()
        if phase == "lift":
            wrist = c["motion"]["lift_height_m"] * s
        if phase == "place":
            if getattr(w, "table_force", 0.0) > 0.75 * w.mass * 9.81:
                table_latched = True
            if not table_latched:
                wrist = start_z * (1.0 - s)
        if phase == "retreat":
            wrist = start_z + (c["motion"]["withdraw_height_m"] - start_z) * s
        for n, val in (targets(cmd) | {"WristSlide": wrist}).items():
            u[b.joint_qd_start[joints[n]]] = val
        w.ctl.joint_target_pos.assign(u)

    w.control = control
    return w


def build_fixture(asset: str, assets_root: Path | str | None = None):
    if asset in ("m3025", "xhand1", "leap_uskin"):
        return articulated(asset, assets_root)
    if asset == "tesollo_dex01":
        return tesollo(assets_root)
    if asset == "o10":
        return o10(assets_root)
    if asset == "op3":
        from benchmark_v4.actuators.op3 import build_online_fixture
        return build_online_fixture(assets_root)
    raise ValueError(f"Unsupported actuator for online SDF: {asset}")
