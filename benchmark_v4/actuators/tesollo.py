"""Tesollo DG-5F + ADI DEX-01 full 20-joint hand grasp (spring_balls & hydroelastic)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from benchmark_v4.actuators.paths import asset_dir, require_fresh_output
from benchmark_v4.actuators.registry import spring_profile
from benchmark_v4.actuators.runtime import Region, bind_sensor_tree, contact_array, install_hydro_runtime
from benchmark_v4.actuators.spring_m3025 import ramp


def run(method: str, out: Path, steps: int = 0, assets_root: Path | str | None = None) -> dict | None:
    import mujoco as mj
    import newton
    from newton.geometry import HydroelasticSDF
    from pxr import Gf, Usd, UsdGeom
    import warp as wp

    if method not in ("spring_balls", "hydroelastic"):
        raise ValueError(f"Expected spring_balls or hydroelastic, got {method}")
    out = require_fresh_output(out)
    base_dir = asset_dir("tesollo_dex01", assets_root)
    init = np.load(base_dir / "initial.npz")
    layout = np.load(base_dir / "dex01_layout_740.npz")
    pattern = np.load(base_dir / "site_basis.npy")
    plan = np.load(base_dir / "dex_grasp_plan.npz")["q"]

    xyz = layout["local_pos_m"]
    normals = layout["local_normal"]
    count = len(xyz)
    mask = init["mask"]
    center = init["center"]
    radius = 0.016
    half = 0.019
    mass = 0.035
    ball_radius = 0.48 * float(np.median(cKDTree(xyz).query(xyz, k=2)[0][:, 1]))
    spring = method == "spring_balls"
    dt = 0.0001 if spring else 0.0005

    stage = Usd.Stage.Open(str(base_dir / "physics.usdc"))
    root = "/World/envs/env_0/Robot"
    stage.SetEditTarget(stage.GetSessionLayer())
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    b.add_usd(stage, root_path=root, collapse_fixed_joints=False, load_visual_shapes=False)
    bodies = {n.split("/")[-1]: j for j, n in enumerate(b.body_label)}
    joints = {n.split("/")[-1]: j for j, n in enumerate(b.joint_label)}
    drive_names = [f"rj_dg_{k}_{j}" for k in range(1, 6) for j in range(1, 5)]
    dofs = np.array([b.joint_qd_start[joints[n]] for n in drive_names])
    for n, val, d in zip(drive_names, init["q0"], dofs):
        b.joint_q[b.joint_q_start[joints[n]]] = float(val)
        b.joint_target_ke[d] = 18.0
        b.joint_target_kd[d] = 0.65

    hosts = [bodies[f"rl_dg_{k}_sensor"] for k in range(1, 6)]
    shell_ids = [s for h in hosts for s in b.body_shapes[h]]
    host_count = b.body_count
    probe = b.finalize(device="cpu")
    ps = probe.state()
    newton.eval_fk(probe, probe.joint_q, probe.joint_qd, ps)
    known = [list(init["body_names"]).index(f"rl_dg_{k}_sensor") for k in range(1, 6)]
    alignment = float(np.linalg.norm(ps.body_q.numpy()[hosts, :3] - init["body_q"][known, :3], axis=1).max())
    if alignment > 0.001:
        raise ValueError("USD root or initial joint pose mismatch")

    geom_cfg = b.ShapeConfig(density=0.0, gap=0.0, margin=0.0, mu=0.8, has_particle_collision=False)
    common = dict(mu=0.8, density=0.0, gap=0.0, margin=0.0, is_hydroelastic=True, kh=1e10, has_particle_collision=False)
    channels = []
    ids = []
    regions = []
    original_shapes = b.shape_count

    if spring:
        law = spring_profile()["mechanics"]
        joints_added = []
        m_ball = law["mass_kg"] * (ball_radius / law["radius_m"]) ** 3
        sc = b.ShapeConfig(mu=0.8, density=m_ball / (4 * np.pi * ball_radius**3 / 3), ke=2777777.7778, kd=3333.3333, gap=0.0, margin=0.0, has_particle_collision=False)
        for k, host in enumerate(hosts):
            for j in np.flatnonzero(mask[k]):
                ch = k * count + int(j)
                ball = b.add_link(label=f"ball_{ch:04d}")
                jt = b.add_joint_prismatic(
                    host,
                    ball,
                    parent_xform=wp.transform(xyz[j] - ball_radius * normals[j], wp.quat_identity()),
                    axis=normals[j],
                    target_pos=0.0,
                    target_ke=law["k_n_m"],
                    target_kd=2 * 0.85 * np.sqrt(law["k_n_m"] * (m_ball + law["armature_kg"])),
                    limit_lower=law["travel_range_m"][0],
                    limit_upper=law["travel_range_m"][1],
                    armature=law["armature_kg"],
                    label=f"spring_{ch:04d}",
                )
                joints_added.append(jt)
                ids.append(b.add_shape_sphere(ball, radius=ball_radius, cfg=sc, label=f"taxel_{ch:04d}"))
                channels.append(ch)
        bind_sensor_tree(b, joints_added)
    else:
        cache = UsdGeom.XformCache()
        for k, host in enumerate(hosts):
            path = root + f"/rl_dg_{k + 1}_sensor"
            parent = stage.GetPrimAtPath(path)
            prim = stage.GetPrimAtPath(path + "/collision")
            geom = UsdGeom.Mesh(prim)
            relative = cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(parent).GetInverse()
            v = np.asarray([relative.Transform(Gf.Vec3d(*map(float, pt))) for pt in geom.GetPointsAttr().Get()], dtype=np.float32)
            ix = np.array(geom.GetFaceVertexIndicesAttr().Get())
            counts = np.array(geom.GetFaceVertexCountsAttr().Get())
            faces = []
            a = 0
            for n in counts:
                poly = ix[a : a + n]
                faces.extend([[poly[0], poly[j], poly[j + 1]] for j in range(1, n - 1)])
                a += n
            faces_arr = np.asarray(faces, np.int32)
            mesh = newton.Mesh(v, faces_arr.ravel(), compute_inertia=False)
            mesh.build_sdf(target_voxel_size=0.0003, narrow_band_range=(-0.002, 0.002))
            sid = b.add_shape_mesh(host, mesh=mesh, cfg=b.ShapeConfig(**common), label=f"hydro_pad_{k}")
            for s in range(sid):
                b.add_shape_collision_filter_pair(sid, s)
            ids.append(sid)
            regions.append(Region(str(k), xyz, pattern, layout["layout_uv"], v, faces_arr, np.arange(count) + k * count))

    support = b.add_shape_box(-1, xform=wp.transform(center - [0, 0, half + 0.009], wp.quat_identity()), hx=0.009, hy=0.009, hz=0.009, cfg=geom_cfg, label="stand")
    obj = b.add_body(xform=wp.transform(center, wp.quat(*Rotation.from_matrix(init["object_rotation"]).as_quat())), label="free_cylinder")
    volum = 2 * np.pi * radius**2 * half
    load = b.add_shape_cylinder(obj, radius=radius, half_height=half, cfg=b.ShapeConfig(density=mass / volum, gap=0.0, margin=0.0, mu=0.8), label="cylinder_rigid")
    for s in shell_ids:
        b.add_shape_collision_filter_pair(s, load)
    if not spring:
        for s in range(original_shapes):
            for other_shape in range(s):
                b.add_shape_collision_filter_pair(s, other_shape)
            b.add_shape_collision_filter_pair(s, load)
            b.add_shape_collision_filter_pair(s, support)
        for s in ids:
            b.add_shape_collision_filter_pair(s, load)
            b.add_shape_collision_filter_pair(s, support)
        hload = b.add_shape_cylinder(obj, radius=radius, half_height=half, cfg=b.ShapeConfig(**common, sdf_target_voxel_size=0.0003, sdf_narrow_band_range=(-0.002, 0.002)), label="cylinder_hydro")
        for s in range(hload):
            if s not in ids:
                b.add_shape_collision_filter_pair(s, hload)

    device = "cpu" if spring else "cuda:0"
    model = b.finalize(device=device)
    s0, s1 = model.state(), model.state()
    ctl = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    if not spring:
        hydro = HydroelasticSDF.Config(output_contact_surface=True, reduce_contacts=False, anchor_contact=False, moment_matching=False, pre_prune_contacts=False, mc_edge_clamp_min=0.02, buffer_fraction=1.0, buffer_mult_iso=4, buffer_mult_contact=4)
        pipe = newton.CollisionPipeline(model, rigid_contact_max=8192, reduce_contacts=False, sdf_hydroelastic_config=hydro)
        contacts = pipe.contacts()
    else:
        contacts = None
    solver = newton.solvers.SolverMuJoCo(
        model,
        use_mujoco_cpu=spring,
        use_mujoco_contacts=spring,
        integrator="implicitfast",
        cone="elliptic",
        impratio=10.0 if spring else 100.0,
        iterations=100,
        skip_visual_only_geoms=False,
        **({} if spring else dict(nconmax=8192, njmax=32768)),
    )
    if not spring:
        install_hydro_runtime(solver, contacts, pipe, 0.0002, dt_s=dt, tangent_law="implicit_velocity")
    if solver.newton_shape_to_mjc_geom is None:
        solver._create_inverse_shape_mapping()
    gm = solver.newton_shape_to_mjc_geom.numpy().ravel()
    objgeom = [gm[load]] if spring else [gm[load], gm[hload]]
    mm = solver.mj_model
    readgeom = {gm[g]: j for j, g in zip(channels, ids)} if spring else {gm[g]: k for k, g in enumerate(ids)}
    if spring:
        mm.geom_contype[:] = 1
        mm.geom_conaffinity[:] = 4
        mm.geom_contype[list(readgeom)] = 2
        mm.geom_conaffinity[list(readgeom)] = 4
        mm.geom_contype[gm[load]] = 4
        mm.geom_conaffinity[gm[load]] = 3
        valid_shell = [gm[s] for s in shell_ids if gm[s] >= 0]
        mm.geom_contype[valid_shell] = 0
        mm.geom_conaffinity[valid_shell] = 0
        for g in readgeom:
            mm.geom_priority[g] = 1
            mm.geom_solref[g] = [0.0006, 1.0]
            mm.geom_solimp[g] = [0.0, 0.95, 0.00001, 0.5, 2.0]
        for k in range(mm.nbody):
            group = mm.geom_bodyid == k
            mm.body_contype[k] = np.bitwise_or.reduce(mm.geom_contype[group], initial=0)
            mm.body_conaffinity[k] = np.bitwise_or.reduce(mm.geom_conaffinity[group], initial=0)

    view = np.r_[np.arange(host_count), obj]
    names = np.asarray(model.body_label)[view]
    u = ctl.joint_target_pos.numpy().copy()
    rows = []
    phase_names = ["preclose", "close", "grip_hold", "lift", "lift_hold", "place", "release", "settle_released"]
    stride = round(0.005 / dt)
    full_steps = round(4.6 / dt) + 1
    end = min(steps or full_steps, full_steps)
    smoke_limited = bool(steps and end < full_steps)
    guard = np.inf
    samples = 0
    win_start_idx = 0

    for i in range(end):
        t = i * dt
        if not i % stride:
            close = ramp(t, 0.25, 1.25) - ramp(t, 3.60, 4.30)
            lift = ramp(t, 1.45, 2.15) - ramp(t, 2.92, 3.52)
            u[dofs] = (plan[0] + (plan[1] - plan[0]) * close + (plan[2] - plan[1]) * lift).ravel()
            ctl.joint_target_pos.assign(u)
            win_start_idx = i
            win_target = min(stride, end - i)
            q = s0.body_q.numpy()[view].copy()
        if i % stride == win_target // 2:
            q = s0.body_q.numpy()[view].copy()
        s0.clear_forces()
        if not spring:
            pipe.collide(s0, contacts)
        solver.step(s0, s1, ctl, contacts, dt)
        s0, s1 = s1, s0
        if spring and i % stride == 0:
            q_now = s0.body_q.numpy()[view]
            par_now = Rotation.from_quat(q_now[hosts, 3:]).as_matrix()
            p_now = q_now[-1, :3]
            rot_now = Rotation.from_quat(q_now[-1, 3:]).as_matrix()
            for k, host in enumerate(hosts):
                ov = xyz[~mask[k]] @ par_now[k].T + q_now[host, :3]
                if not len(ov):
                    continue
                local = (ov - p_now) @ rot_now
                dist = np.stack([np.linalg.norm(local[:, :2], axis=1) - radius, np.abs(local[:, 2]) - half], axis=1)
                guard = min(guard, float(np.min(np.linalg.norm(np.maximum(dist, 0.0), axis=1) + np.minimum(dist.max(1), 0.0))))
            if guard < 0.001:
                raise ValueError(("omitted interface approached: expand the sweep set", guard))

        f = np.zeros((5 * count, 3))
        other = np.zeros(3)
        allf = np.zeros(3)
        floor = np.zeros(3)
        outside = np.zeros((5, 3))
        if spring:
            for ic, c in enumerate(solver.mj_data.contact):
                g0, g1 = int(c.geom[0]), int(c.geom[1])
                if gm[load] not in (g0, g1):
                    continue
                g = g0 if g1 == gm[load] else g1
                raw = np.zeros(6)
                mj.mj_contactForce(mm, solver.mj_data, ic, raw)
                world = c.frame.reshape(3, 3).T @ raw[:3] * (1.0 if g1 == gm[load] else -1.0)
                allf += world
                if g in readgeom:
                    f[readgeom[g]] -= world
                else:
                    other += world
                if g == gm[support]:
                    floor += world
        else:
            raw = contact_array(solver)
            g = raw[:, :2].astype(int)
            forces = np.einsum("nk,nkj->nj", raw[:, 15:18], raw[:, 6:15].reshape(-1, 3, 3))
            side = np.isin(g, objgeom)
            target = side.any(1)
            onobj = np.where(side[:, 1], 1.0, -1.0)[:, None] * forces
            allf = onobj[target].sum(0) if target.any() else np.zeros(3)
            other = onobj[target & ~np.isin(g, list(readgeom)).any(1)].sum(0) if target.any() else np.zeros(3)
            floor = onobj[target & (g == gm[support]).any(1)].sum(0) if target.any() else np.zeros(3)
            surface = pipe.hydroelastic_sdf.get_contact_surface()
            n = int(surface.face_contact_count.numpy()[0])
            if n > surface.max_num_face_contacts or int(contacts.rigid_contact_count.numpy()[0]) > 8192:
                raise ValueError("contact capacity exceeded")
            if n:
                tri = surface.contact_surface_point[: 3 * n].numpy().reshape(n, 3, 3)
                tree = cKDTree(tri.mean(1))
                q_now = s0.body_q.numpy()[view]
                par_now = Rotation.from_quat(q_now[hosts, 3:]).as_matrix()
                cos_lim = 0.8 / np.sqrt(1.0 + 0.8 * 0.8) + 1e-6
                for geom, k in readgeom.items():
                    sel = np.flatnonzero((g == geom).any(1) & target & (raw[:, 15] > 0))
                    if not len(sel):
                        continue
                    dist, ix = tree.query(raw[sel, 3:6])
                    if max(dist) > 1e-5 or len(np.unique(ix)) < len(sel):
                        raise ValueError("face association")
                    local_tri = (tri[ix].astype(float) - q_now[hosts[k], :3]) @ par_now[k]
                    face_normal = (raw[sel, 6:9] * np.where(g[sel, 1] == geom, 1.0, -1.0)[:, None]) @ par_now[k]
                    outside[k] = regions[k].distribute(local_tri, -onobj[sel], f, face_normal, cos_lim)
        if samples == 0:
            sum_f, sum_other, sum_all, sum_floor, sum_out = np.zeros_like(f), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros((5, 3))
        sum_f += f
        sum_other += other
        sum_all += allf
        sum_floor += floor
        sum_out += outside
        samples += 1
        flush_partial = bool(i == end - 1 and (not rows or smoke_limited))
        if samples < stride and not flush_partial:
            continue
        f, other, allf, floor, outside = sum_f / samples, sum_other / samples, sum_all / samples, sum_floor / samples, sum_out / samples
        w_start = win_start_idx * dt
        w_end = (i + 1) * dt
        t_out = (i + 1 - stride / 2.0) * dt if samples == stride else 0.5 * (w_start + w_end)
        n_sub = samples
        samples = 0
        parent = Rotation.from_quat(q[hosts, 3:]).as_matrix()
        B = parent[:, None] @ pattern
        local = np.einsum("pni,pnij->pnj", f.reshape(5, count, 3), B).reshape(-1, 3)
        phase = phase_names[np.searchsorted([0.25, 1.25, 1.45, 2.15, 2.92, 3.6, 4.3], t_out, side="right")]
        rows.append((t_out, w_start, w_end, n_sub, phase, q, local.astype(np.float32), parent, other, allf, floor, outside))

    t_arr, ts_arr, te_arr, nsub_arr, ph_arr, q_arr, f_arr, parents, oth_arr, all_arr, flr_arr, out_arr = map(np.asarray, zip(*rows))
    hold = ph_arr == "lift_hold"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "signals.npz",
        time_s=t_arr,
        phase=ph_arr,
        pose_time_s=t_arr,
        window_start_s=ts_arr,
        window_end_s=te_arr,
        window_substeps=nsub_arr.astype(np.int16),
        force_uvn_N=f_arr,
        valid=np.isfinite(f_arr),
        pad_basis_world=parents,
        taxel_basis_pad=np.tile(pattern, (5, 1, 1)),
        body_pose_xyzw=q_arr,
        body_names=names,
        object_pose_xyzw=q_arr[:, -1],
        object_mass_kg=mass,
        object_radius_m=radius,
        object_height_m=2 * half,
        channel_id=np.arange(5 * count),
        pad_index=np.arange(5 * count) // count,
        taxel_uv_m=np.tile((layout["layout_uv"] - layout["layout_uv"].mean(0)) * (ball_radius / 0.48), (5, 1)),
        taxel_chart_pixel=np.tile(layout["layout_uv"], (5, 1)),
        other_object_force_world_N=oth_arr,
        all_object_force_world_N=all_arr,
        support_normal_force_N=flr_arr[:, 2],
        outside_force_world_N=out_arr,
    )
    share = -np.einsum("tpni,nji,tpkj->tk", f_arr.reshape(len(t_arr), 5, count, 3), pattern, parents)
    closure = float(abs(share + oth_arr - out_arr.sum(1) - all_arr).max())
    meta: dict = dict(
        asset="tesollo_dex01",
        method=method,
        action="cylinder_grasp",
        semantics="native",
        force_side="on_sensor",
        compression_sign="negative_F_n",
        physical_calibration=False,
        unit="N",
        channels=5 * count,
        frames=len(t_arr),
        dt_s=dt,
        steps_executed=end,
        expected_steps=full_steps,
        simulated_s=end * dt,
        full_duration_s=4.6,
        run_mode="smoke" if smoke_limited else "full",
        smoke_limited=smoke_limited,
        partition_error_N=closure,
        initial_mount_mismatch_m=alignment,
        force_window_s=stride * dt,
        force_window_timestamp="midpoint",
        force_window_substeps=int(nsub_arr[-1]) if len(nsub_arr) == 1 else stride,
    )
    if spring:
        meta.update(vertical_feedback="freeze", active_spring_dofs=int(mask.sum()), excluded_site_min_clearance_m=guard, ball_radius_m=ball_radius)
    if smoke_limited or not hold.any():
        smoke_checks = dict(
            has_frames=len(t_arr) >= 1,
            finite_outputs=bool(np.isfinite(f_arr).all() and np.isfinite(q_arr).all()),
            same_step_closure=closure < 1e-4,
        )
        meta.update(
            smoke_checks=smoke_checks,
            smoke_passed=all(smoke_checks.values()),
            full_physical_acceptance=False,
            passed=False,
        )
    else:
        rise = float(np.min(q_arr[hold, -1, 2]) - q_arr[0, -1, 2])
        drift = float(np.linalg.norm(np.ptp(q_arr[hold, -1, :3], axis=0)))
        err = float(np.linalg.norm(all_arr[hold].mean(0) - [0.0, 0.0, mass * 9.81]) / (mass * 9.81))
        gates = dict(
            airborne=rise > 0.006,
            stable=drift < 0.0015,
            table_clear=bool(abs(flr_arr[hold]).max() < 0.002),
            released=bool(abs(f_arr[-20:]).max() < 0.01),
            complete=end == full_steps,
            weight_balance=err < 0.05,
            same_step_closure=closure < 1e-4,
        )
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
