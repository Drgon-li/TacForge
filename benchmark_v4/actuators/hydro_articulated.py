"""Articulated Newton hydroelastic grasps for M3025, XHAND1, and LEAP+uSkin."""

from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.transform import Rotation

from benchmark_v4.actuators.paths import asset_dir, require_fresh_output
from benchmark_v4.actuators.runtime import Region, closed_skin, contact_array, install_hydro_runtime
from benchmark_v4.actuators.sdf_math import load_obj_triangles
from benchmark_v4.actuators.spring_leap import make_scene as leap_scene
from benchmark_v4.actuators.spring_m3025 import ramp, scene as m3025_scene
from benchmark_v4.actuators.spring_xhand1 import make_scene as xhand_scene


def fixture(asset: str, assets_root: Path | str | None = None):
    if asset == "m3025":
        base_dir = asset_dir("m3025", assets_root)
        src = ET.fromstring(m3025_scene(False, assets_root))
        regions = []
        j = json.loads((base_dir / "m3025.json").read_text(encoding="utf-8"))
        pts = np.asarray(j["positions_m"], dtype=np.float64)
        nodes, faces = load_obj_triangles(base_dir / "mujoco" / "converted_meshes" / "collision_convex_hull.obj")
        for k, side in enumerate(("left", "right")):
            name = f"{side}_m3025"
            g = src.find(f".//geom[@name='{name}_contact']")
            g.set("contype", "0")
            g.set("conaffinity", "0")
            regions.append(Region(name, pts, np.tile(np.eye(3), (77, 1, 1)), pts[:, :2], nodes, faces, np.arange(77) + 77 * k))
        motion = lambda t: np.array([-0.4 + 0.30 * (ramp(t, 0.30, 1.05) - ramp(t, 2.95, 3.48)), 0.048 * (ramp(t, 1.22, 1.95) - ramp(t, 2.38, 2.9))])
        return src, regions, motion, ("cylinder", "load", 0.0125, 0.019), 3.75, [0.3, 1.05, 1.22, 1.95, 2.38, 2.9, 3.48]

    if asset == "xhand1":
        xml, pinch, _, hosts, bases, uv = xhand_scene(springs=False, assets_root=assets_root)
        src = ET.fromstring(xml)
        regions = []
        start = 0.71 * pinch
        start[3:6] = pinch[3:6]
        start[3] = -0.174
        end = 0.97 * pinch
        end[3:6] = pinch[3:6]
        for k, name in enumerate(hosts):
            host = src.find(f".//body[@name='{name}']")
            sites = host.findall("site")
            pts = np.array([np.fromstring(s.get("pos"), sep=" ") for s in sites])
            ii = np.arange(120).reshape(10, 12)
            a = ii[:-1, :-1].ravel()
            d = ii[1:, 1:].ravel()
            tris = np.vstack([np.c_[a, ii[:-1, 1:].ravel(), d], np.c_[a, d, ii[1:, :-1].ravel()]])
            sl = slice(120 * k, 120 * (k + 1))
            verts, faces = closed_skin(pts, bases[sl, :, 2], tris, 0.001)
            for child in list(host.findall("body")):
                if child.get("name", "").startswith("ball_"):
                    host.remove(child)
            regions.append(Region(name, pts, bases[sl], uv[sl], verts, faces, np.arange(120) + 120 * k))

        def lift_profile(t, s0, s1):
            u = float(np.clip((t - s0) / (s1 - s0), 0.0, 1.0))
            return u**3 * (10 + u * (-15 + 6 * u))

        def original_motion(t):
            return np.r_[start + (end - start) * (ramp(t, 0.20, 1.65) - ramp(t, 3.65, 4.22)), 0.042 * (lift_profile(t, 1.87, 2.57) - lift_profile(t, 3.05, 3.62))]

        old_clock = np.array([0.0, 1.87, 2.57, 3.05, 3.62, 4.5])
        new_clock = np.r_[0.0, np.cumsum(np.diff(old_clock) * np.array([1.0, 2.0, 1.0, 2.0, 1.0]))]
        motion = lambda t: original_motion(float(np.interp(t, new_clock, old_clock)))
        bounds = np.interp([0.2, 1.65, 1.87, 2.57, 3.05, 3.62, 4.22], old_clock, new_clock).tolist()
        return src, regions, motion, ("load", "load_geom", 0.016, 0.019), float(new_clock[-1]), bounds

    if asset == "leap_uskin":
        base_dir = asset_dir("leap_uskin", assets_root)
        src = ET.fromstring(leap_scene(springs=False, assets_root=assets_root))
        z = np.load(base_dir / "layout_motion.npz")
        regions = []
        for parent in src.iter("body"):
            for child in list(parent.findall("body")):
                if child.get("name", "").startswith("ball_"):
                    parent.remove(child)
        for k in range(18):
            ids = np.flatnonzero(z["pad_index"] == k)
            pts = z["xyz"][ids]
            basis = z["bases"][ids]
            uv = z["taxel_uv_m"][ids]
            tri = Delaunay(uv).simplices
            verts, faces = closed_skin(pts, basis[:, :, 2], tri, 0.001)
            regions.append(Region(str(z["hosts"][ids[0]]), pts, basis, uv, verts, faces, ids))
        times = z["time_s"] - z["time_s"][0]
        command = z["ctrl"]
        motion = lambda t: np.array([np.interp(t, times, col) for col in command.T])
        return src, regions, motion, ("held_cylinder", "load_geom", 0.015, 0.03375), float(times[-1]), None

    raise ValueError(f"Unsupported articulated hydroelastic asset: {asset}")


def run(asset: str, out: Path, limit: int = 0, paired: bool = False, assets_root: Path | str | None = None) -> dict | None:
    import mujoco as mj
    import newton
    from newton.geometry import HydroelasticSDF

    out = require_fresh_output(out)
    src, regions, motion, (objname, loadname, r, half), duration, bounds = fixture(asset, assets_root)
    xml = ET.tostring(src, encoding="unicode")
    reference = mj.MjModel.from_xml_string(xml)
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    newton.solvers.SolverMuJoCo.register_custom_attributes(b)
    kwargs = dict(visual_classes=("xhand_visual",), collider_classes=("xhand_collision",)) if asset == "xhand1" else {}
    b.add_mjcf(xml, collapse_fixed_joints=False, parse_visuals=False, parse_sites=asset == "m3025", ctrl_direct=True, **kwargs)
    joints = {n.split("/")[-1]: j for j, n in enumerate(b.joint_label)}
    init = motion(0.0)
    if asset == "m3025":
        initial = np.load(asset_dir("m3025", assets_root) / "initial_qpos.npy")
        for j in range(reference.njnt):
            name = mj.mj_id2name(reference, mj.mjtObj.mjOBJ_JOINT, j)
            if name in joints and name != "free_cylinder":
                b.joint_q[b.joint_q_start[joints[name]]] = initial[reference.jnt_qposadr[j]]
    elif asset == "leap_uskin":
        z = np.load(asset_dir("leap_uskin", assets_root) / "layout_motion.npz")
        for name, j in joints.items():
            ref_id = mj.mj_name2id(reference, mj.mjtObj.mjOBJ_JOINT, name)
            if ref_id >= 0 and reference.jnt_qposadr[ref_id] < len(z["q0"]) and name != "free_load":
                b.joint_q[b.joint_q_start[j]] = z["q0"][reference.jnt_qposadr[ref_id]]
    else:
        for e, val in zip(src.find("actuator"), init):
            name = e.get("joint")
            if name in joints:
                b.joint_q[b.joint_q_start[joints[name]]] = val

    bodies = {n.split("/")[-1]: j for j, n in enumerate(b.body_label)}
    obj = bodies[objname]
    sids = {n.split("/")[-1]: i for i, n in enumerate(b.shape_label)}
    old_load = sids[loadname]
    original_count = b.shape_count
    native_geom = [mj.mj_name2id(reference, mj.mjtObj.mjOBJ_GEOM, label.split("/")[-1]) for label in b.shape_label]
    for i, gi in enumerate(native_geom):
        if gi < 0:
            continue
        for j, gj in enumerate(native_geom[:i]):
            if gj < 0:
                continue
            if not ((reference.geom_contype[gi] & reference.geom_conaffinity[gj]) or (reference.geom_contype[gj] & reference.geom_conaffinity[gi])):
                b.add_shape_collision_filter_pair(i, j)
    for j in range(original_count):
        b.shape_gap[j] = 0.0
        b.shape_margin[j] = 0.0
        for k in range(j):
            if old_load not in (j, k):
                b.add_shape_collision_filter_pair(j, k)
        if j == old_load:
            continue
        if asset == "m3025" and j != sids["support"]:
            b.add_shape_collision_filter_pair(j, old_load)
        elif native_geom[j] < 0 or not (b.shape_flags[j] & newton.ShapeFlags.COLLIDE_SHAPES):
            b.add_shape_collision_filter_pair(j, old_load)

    dt = 0.00025 if asset == "leap_uskin" else 0.0005
    voxel = 0.00075 if asset == "leap_uskin" else 0.0003
    common = dict(mu=0.8, density=0.0, gap=0.0, margin=0.0, kh=1e9 if asset == "leap_uskin" else 1e10, is_hydroelastic=True, has_particle_collision=False)
    pads = []
    for i, p in enumerate(regions):
        mesh = newton.Mesh(p.verts.astype(np.float32), p.faces.astype(np.int32).ravel(), compute_inertia=False)
        mesh.build_sdf(target_voxel_size=voxel, narrow_band_range=(-0.002, 0.002))
        sid = b.add_shape_mesh(bodies[p.body], mesh=mesh, cfg=b.ShapeConfig(**common), label=f"hydro_pad_{i}")
        for j in range(sid):
            b.add_shape_collision_filter_pair(sid, j)
        pads.append(sid)
    load = b.add_shape_cylinder(obj, radius=r, half_height=half, cfg=b.ShapeConfig(**common, sdf_target_voxel_size=voxel, sdf_narrow_band_range=(-0.002, 0.002)), label="hydro_load")
    for j in range(load):
        if j not in pads:
            b.add_shape_collision_filter_pair(load, j)

    model = b.finalize(device="cuda:0")
    s0, s1 = model.state(), model.state()
    ctl = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    maxcontacts = 8192
    hydro = HydroelasticSDF.Config(
        output_contact_surface=True,
        reduce_contacts=False,
        anchor_contact=False,
        moment_matching=False,
        pre_prune_contacts=False,
        mc_edge_clamp_min=0.02,
        buffer_fraction=1.0,
        buffer_mult_iso=4,
        buffer_mult_contact=4,
    )
    pipe = newton.CollisionPipeline(model, rigid_contact_max=maxcontacts, reduce_contacts=False, sdf_hydroelastic_config=hydro)
    contacts = pipe.contacts()
    solver = newton.solvers.SolverMuJoCo(
        model,
        use_mujoco_cpu=False,
        use_mujoco_contacts=False,
        integrator="implicitfast",
        cone="elliptic",
        impratio=100.0,
        iterations=80,
        nconmax=maxcontacts,
        njmax=maxcontacts * 4,
        skip_visual_only_geoms=False,
    )
    damping_time = {"leap_uskin": 0.0008, "m3025": 0.002, "xhand1": 0.0002}[asset]
    install_hydro_runtime(solver, contacts, pipe, damping_time, dt_s=dt, tangent_law="implicit_velocity")
    if solver.newton_shape_to_mjc_geom is None:
        solver._create_inverse_shape_mapping()
    gm = solver.newton_shape_to_mjc_geom.numpy().ravel()
    pad_geom = gm[pads]
    object_geom = [gm[load], gm[old_load]]
    mm = solver.mj_model
    for name in ("actuator_gainprm", "actuator_biasprm"):
        raw_value = getattr(reference, name)
        getattr(mm, name)[:] = raw_value
        device_value = getattr(solver.mjw_model, name)
        data = device_value.numpy()
        data[...] = raw_value
        device_value.assign(data)
    if asset == "m3025":
        original_sites = {site.get("name"): np.fromstring(site.get("pos", "0 0 0"), sep=" ") for site in src.iter("site")}
        for row, conn in enumerate(src.find("equality").findall("connect")):
            for side in range(2):
                mm.eq_data[row, 3 * side : 3 * side + 3] = original_sites[conn.get(f"site{side + 1}")]
        device_eq = solver.mjw_model.eq_data
        data = device_eq.numpy()
        data[...] = mm.eq_data
        device_eq.assign(data)

    counts = sum(len(p.channels) for p in regions)
    pad_index = np.zeros(counts, int)
    uv = np.zeros((counts, 2))
    base = np.zeros((counts, 3, 3))
    hosts = np.zeros(counts, int)
    for i, p in enumerate(regions):
        pad_index[p.channels] = i
        uv[p.channels] = p.uv
        base[p.channels] = p.bases
        hosts[p.channels] = bodies[p.body]

    rows = []
    u = ctl.mujoco.ctrl.numpy().copy()
    dt_n = round(0.005 / dt)
    full_steps = int(round(duration / dt)) + 1
    end = min(limit or full_steps, full_steps)
    smoke_limited = bool(limit and end < full_steps)
    integrate = asset in ("leap_uskin", "m3025")
    if paired and not integrate:
        raise ValueError("Paired snapshots require integrated hydroelastic readout")
    comparisons = []
    max_substep_residual = 0.0
    grasp_latched = False
    finger_channels = np.array([label.split("/")[-1] != "palm" for label in np.array(model.body_label)[hosts]])
    finger_target_N = 2 * 0.035 * 9.81 / common["mu"]
    cos_limit = common["mu"] / np.sqrt(1.0 + common["mu"] ** 2) + 1e-6
    in_window = 0

    for i in range(end):
        t = i * dt
        if i % dt_n == 0 and not grasp_latched:
            u[:] = motion(t)
            ctl.mujoco.ctrl.assign(u)
        if integrate or i % dt_n == 0:
            q = s0.body_q.numpy().copy()
            if not np.isfinite(q).all() or np.linalg.norm(q[:, 3:], axis=1).min() < 0.9:
                raise ValueError(("invalid input pose", i, t))
        s0.clear_forces()
        pipe.collide(s0, contacts)
        if int(contacts.rigid_contact_count.numpy()[0]) > maxcontacts:
            raise RuntimeError(("contact budget exceeded before solve", asset, i, maxcontacts))
        solver.step(s0, s1, ctl, contacts, dt)
        s0, s1 = s1, s0
        if not integrate and i % dt_n:
            continue
        ff = np.zeros((counts, 3))
        outside = np.zeros((len(regions), 3))
        floor = np.zeros(3)
        raw = contact_array(solver)
        g = raw[:, :2].astype(int)
        forces = np.einsum("nk,nkj->nj", raw[:, 15:18], raw[:, 6:15].reshape(-1, 3, 3))
        obj_side = np.isin(g, object_geom)
        target = obj_side.any(1)
        on_obj = np.where(obj_side[:, 1], 1.0, -1.0)[:, None] * forces
        allf = on_obj[target].sum(0)
        other = on_obj[target & ~np.isin(g, pad_geom).any(1)].sum(0)
        if "support" in sids:
            floor = on_obj[target & (g == gm[sids["support"]]).any(1)].sum(0)
        sf = pipe.hydroelastic_sdf.get_contact_surface()
        n = int(sf.face_contact_count.numpy()[0])
        rc = int(contacts.rigid_contact_count.numpy()[0])
        if n > sf.max_num_face_contacts or rc > maxcontacts:
            raise RuntimeError(("contact capacity exceeded", i, n, sf.max_num_face_contacts, rc, maxcontacts))
        if n:
            tri = sf.contact_surface_point[: 3 * n].numpy().reshape(n, 3, 3)
            tree = cKDTree(tri.mean(1))
            for k, p in enumerate(regions):
                sel = np.flatnonzero((g == pad_geom[k]).any(1) & target & (raw[:, 15] > 0))
                if not len(sel):
                    continue
                dist, ix = tree.query(raw[sel, 3:6])
                hh = bodies[p.body]
                Rk = Rotation.from_quat(q[hh, 3:]).as_matrix()
                if max(dist) > 1e-5 or len(np.unique(ix)) < len(sel):
                    raise ValueError("face association")
                local_tri = (tri[ix].astype(float) - q[hh, :3]) @ Rk
                v = -on_obj[sel]
                witness = p.tree.query(local_tri.mean(1))[1]
                inward = (raw[sel, 6:9] * np.where(g[sel, 1] == pad_geom[k], 1.0, -1.0)[:, None]) @ Rk
                front = np.sum(inward * p.bases[witness, :, 2], axis=1) < -0.15
                if asset == "leap_uskin":
                    outside[k] = p.distribute(local_tri, v, ff, inward, cos_limit)
                else:
                    outside[k] = v[~front].sum(0)
                    p.distribute(local_tri[front], v[front], ff)
        R = Rotation.from_quat(q[hosts, 3:]).as_matrix() @ base
        local = np.einsum("ci,cij->cj", ff, R)
        if asset == "leap_uskin" and i % dt_n == 0 and -local[finger_channels, 2].sum() >= finger_target_N:
            grasp_latched = True
        w_start, w_end, n_sub = t, t, 1
        if integrate:
            offset = i % dt_n
            if offset == 0:
                window_start = t
                win_target = min(dt_n, end - i)
                impulses = [np.zeros_like(x) for x in (ff, other, allf, floor, outside)]
                in_window = 0
                mid_q, mid_R = q, R
                if paired:
                    first_local, first_all = local.copy(), allf.copy()
                    mid_local, mid_all = local.copy(), allf.copy()
            if offset == win_target // 2:
                mid_q, mid_R = q, R
                if paired:
                    mid_local, mid_all = local.copy(), allf.copy()
            residual = allf - other + ff.sum(axis=0) + outside.sum(axis=0)
            max_substep_residual = max(max_substep_residual, float(np.max(np.abs(residual))))
            for impulse, value in zip(impulses, (ff, other, allf, floor, outside)):
                impulse += dt * value
            in_window += 1
            flush_partial = bool(i == end - 1 and (not rows or smoke_limited))
            if offset + 1 < dt_n and not flush_partial:
                continue
            ff, other, allf, floor, outside = [a / (in_window * dt) for a in impulses]
            w_start = window_start
            w_end = window_start + in_window * dt
            t = window_start + (in_window // 2) * dt if in_window == dt_n else 0.5 * (w_start + w_end)
            n_sub = in_window
            q, R = mid_q, mid_R
            local = np.einsum("ci,cij->cj", ff, R)
            in_window = 0
            if paired:
                comparisons.append((window_start, first_local, mid_local, first_all, mid_all))
        phase = (
            "palm_hold" if bounds is None and t > duration - 0.5 else
            "close" if bounds is None else
            ("preclose", "close", "grip_hold", "lift", "lift_hold", "place", "release", "settle_released")[np.searchsorted(bounds, t, side="right")]
        )
        rows.append((t, w_start, w_end, n_sub, phase, q, local, R, other, allf, floor, outside))

    t_arr, ts_arr, te_arr, nsub_arr, ph_arr, q_arr, f_arr, R_arr, oth_arr, all_arr, flr_arr, out_arr = map(np.asarray, zip(*rows))
    hold = np.isin(ph_arr, ["lift_hold", "palm_hold"])
    out.mkdir(parents=True, exist_ok=True)
    timing = (
        dict(force_window_start_s=ts_arr, force_window_end_s=te_arr, force_window_substeps=nsub_arr.astype(np.int16))
        if integrate
        else {}
    )
    if paired and comparisons:
        starts, first, mid, first_all, mid_all = map(np.asarray, zip(*comparisons))
        np.savez_compressed(
            out / "paired_snapshot.npz",
            time_s=starts,
            midpoint_time_s=t_arr,
            first_force_uvn_N=first,
            midpoint_force_uvn_N=mid,
            first_all_object_force_world_N=first_all,
            midpoint_all_object_force_world_N=mid_all,
        )
    np.savez_compressed(
        out / "signals.npz",
        **timing,
        time_s=t_arr,
        phase=ph_arr,
        pose_time_s=t_arr,
        basis_world=R_arr,
        force_uvn_N=f_arr,
        valid=np.isfinite(f_arr),
        body_pose_xyzw=q_arr,
        body_names=model.body_label,
        object_pose_xyzw=q_arr[:, obj],
        object_mass_kg=0.035,
        object_radius_m=r,
        object_height_m=2 * half,
        channel_id=np.arange(counts),
        pad_index=pad_index,
        taxel_uv_m=uv,
        other_object_force_world_N=oth_arr,
        all_object_force_world_N=all_arr,
        support_normal_force_N=flr_arr[:, 2],
        outside_force_world_N=out_arr,
    )
    closure = float(abs(oth_arr - np.einsum("tci,tcji->tj", f_arr, R_arr) - out_arr.sum(1) - all_arr).max())
    meta: dict = dict(
        asset=asset,
        method="hydroelastic",
        action="cylinder_grasp" if bounds else "palm_hold",
        semantics="native",
        force_side="on_sensor",
        compression_sign="negative_F_n",
        unit="N",
        channels=counts,
        frames=len(t_arr),
        partition_error_N=closure,
        dt_s=dt,
        steps_executed=end,
        expected_steps=full_steps,
        simulated_s=end * dt,
        full_duration_s=duration,
        run_mode="smoke" if smoke_limited else "full",
        smoke_limited=smoke_limited,
        readout_Hz=1.0 / (dt * dt_n),
        kh_N_m3=common["kh"],
        damping_time_s=damping_time,
        sdf_target_voxel_m=voxel,
        friction_coefficient=common["mu"],
        physical_calibration=False,
    )
    if integrate:
        meta.update(
            force_window_s=dt_n * dt,
            readout_mode="per-taxel world impulse / window duration",
            force_window_timestamp="midpoint",
            force_window_substeps=int(nsub_arr[-1]) if len(nsub_arr) == 1 else dt_n,
            trailing_substeps_excluded=0 if smoke_limited else end % dt_n,
            max_substep_world_residual_N=max_substep_residual,
        )
    if asset == "leap_uskin":
        meta.update(rigid_backing_enabled=True, finger_target_N=finger_target_N, contact_latched=grasp_latched, front_cosine_min=cos_limit)
    if smoke_limited or not hold.any():
        smoke_checks = dict(
            has_frames=len(t_arr) >= 1,
            finite_outputs=bool(np.isfinite(f_arr).all() and np.isfinite(q_arr).all()),
            same_step_closure=closure < 1e-4,
            compressive_front=float(f_arr[:, :, 2].max()) <= 1e-9,
        )
        if integrate:
            smoke_checks["substep_force_closure"] = max_substep_residual < 1e-4
        meta.update(
            smoke_checks=smoke_checks,
            smoke_passed=all(smoke_checks.values()),
            full_physical_acceptance=False,
            passed=False,
        )
    else:
        rise = float(np.min(q_arr[hold, obj, 2]) - q_arr[0, obj, 2])
        drift = float(np.linalg.norm(np.ptp(q_arr[hold, obj, :3], axis=0)))
        err = float(np.linalg.norm(all_arr[hold].mean(0) - [0.0, 0.0, 0.035 * 9.81]) / (0.035 * 9.81))
        gates = dict(
            complete=end == full_steps,
            stable=drift < 0.005,
            pads_bearing=bool(np.all(np.linalg.norm(f_arr[hold], axis=2).max(1) > 0.001)),
            weight_balance=err < 0.05,
            same_step_closure=closure < 1e-4,
            compressive_front=float(f_arr[:, :, 2].max()) <= 1e-9,
        )
        if bounds:
            gates.update(airborne=rise > 0.02, table_clear=bool(abs(flr_arr[hold]).max() < 0.01), released=bool(abs(f_arr[-20:]).max() < 0.01))
        if integrate:
            gates["substep_force_closure"] = max_substep_residual < 1e-4
        full_ok = all(gates.values())
        meta.update(
            checks=gates,
            full_physical_acceptance=full_ok,
            passed=full_ok,
            hold_rise_m=rise,
            hold_drift_m=drift,
            hold_weight_error_relative=err,
        )
    (out / "source.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
