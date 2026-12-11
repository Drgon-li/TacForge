"""Standalone fingertip press/diagonal-slide reversal (spring_balls, hydroelastic, online_sdf)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from benchmark_v4.actuators.paths import asset_dir, require_fresh_output
from benchmark_v4.actuators.registry import hydro_tip_profile, spring_profile
from benchmark_v4.actuators.runtime import FaceMap, solved_tip_contacts
from benchmark_v4.actuators.sdf_math import _njit, clipped_box_patch, surface_grid
from benchmark_v4.paths import configure_isaac


def _smooth(t: float, start: float, duration: float) -> tuple[float, float]:
    q = float(np.clip((t - start) / duration, 0.0, 1.0))
    return 10 * q**3 - 15 * q**4 + 6 * q**5, (30 * q * q * (1 - q) ** 2) / duration


@dataclass(frozen=True)
class CompactTimeline:
    approach: tuple[float, float] = (0.025, 0.145)
    preload: tuple[float, float] = (0.145, 0.245)
    positive: tuple[float, float, float, float] = (0.29, 0.365, 0.555, 0.62)
    reverse: tuple[float, float, float, float] = (0.655, 0.73, 0.915, 0.98)
    unload: tuple[float, float] = (1.01, 1.12)
    end: float = 1.26


COMPACT = CompactTimeline()


def _pulse(t: float, interval: tuple[float, float, float, float]) -> float:
    a, b, c, d = interval
    return _smooth(t, a, b - a)[0] - _smooth(t, c, d - c)[0]


def drive_diagonal(t: float, q: np.ndarray, v: np.ndarray, release_z: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    approach_end = COMPACT.approach[1]
    unload = COMPACT.unload[0]
    load = np.zeros(4)
    damping = np.zeros(4)
    servo = np.zeros(4)
    if t < approach_end or t >= unload:
        start, end = COMPACT.approach if t < approach_end else COMPACT.unload
        a, da = _smooth(t, start, end - start)
        z, dz = (-0.0004 * a, -0.0004 * da) if t < approach_end else (release_z * (1 - a), -release_z * da)
        servo[2] = 1e6 * (z - q[2]) + 2 * np.sqrt(5e4) * (dz - v[2])
        if t < approach_end:
            servo[2] = max(servo[2], -0.15)
    else:
        start, end = COMPACT.preload
        load[2] = -0.15 * _smooth(t, start, end - start)[0]
        damping[2] = -100.0 * v[2]
    if t < approach_end:
        servo[:2] = -1e6 * q[:2] - 2 * np.sqrt(5e4) * v[:2]
        servo[3] = -q[3] - 0.002 * v[3]
    else:
        damping[:2] = -8.0 * v[:2]
        damping[3] = -0.0005 * v[3]
    level = _pulse(t, COMPACT.positive) - _pulse(t, COMPACT.reverse)
    axis = np.array([2**-0.5, 2**-0.5])
    load[:2] = axis * 0.115 * level
    return load, damping, np.clip(servo, [-1000, -1000, -1000, -1], [1000, 1000, 1000, 1])


def _load_tip_geometry(asset: str, assets_root: Path | str | None = None):
    folder = asset_dir(asset, assets_root)
    if asset != "universa80":
        path = folder / "geometry.npz"
        with np.load(path) as data:
            return data["surface_triangles_m"].copy(), data["surface_xyz_m"].copy(), data["channel_id"].copy(), hashlib.sha256(path.read_bytes()).hexdigest()
    import trimesh

    spec_path = folder / "sensor.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    mesh = spec["meshes"]["silicone"]
    tri = np.asarray(trimesh.load(folder / mesh["file"], process=False).triangles) * mesh["scale_to_m"]
    transform = np.asarray(mesh["T_sensor_from_mesh_m"])
    return tri @ transform[:3, :3].T + transform[:3, 3], np.asarray(spec["layout"]["surface_xyz_m"]), np.arange(80), hashlib.sha256((folder / mesh["file"]).read_bytes()).hexdigest()


def _attach_native_pad(builder, cfg, host, geom):
    import newton
    import warp as wp

    c = cfg["contact"]
    sc = newton.ModelBuilder.ShapeConfig(mu=c["mu"], ke=c["ke_n_m"], kd=c["kd_ns_m"], density=0.0, margin=0.0, has_particle_collision=False)
    if cfg["method"] == "hydroelastic":
        h = cfg["hydroelastic"]
        sc.gap = h["collision_gap_m"]
        sc.is_hydroelastic = True
        sc.kh = h["kh_n_m3"]
        verts, indices = np.unique(geom["surface_triangles_m"].reshape(-1, 3), axis=0, return_inverse=True)
        mesh = newton.Mesh(verts, indices.astype(np.int32).ravel(), compute_inertia=False)
        mesh.build_sdf(target_voxel_size=h["sdf_target_voxel_size_m"], narrow_band_range=tuple(h["sdf_narrow_band_m"]))
        sid = builder.add_shape_mesh(host, mesh=mesh, cfg=sc, label="sensor_element_000")
        return [], [sid], [], []
    mc = cfg["mechanics"]
    radius = mc["radius_m"]
    sc.density = mc["mass_kg"] / (4 * np.pi * radius**3 / 3)
    shapes, joints, balls = [], [], []
    points = geom["surface_xyz_m"]
    for i, point in enumerate(points):
        ball = builder.add_link(label=f"sensor_ball_{i:03d}")
        joints.append(
            builder.add_joint_prismatic(
                host,
                ball,
                parent_xform=wp.transform(point - [0, 0, radius], wp.quat_identity()),
                axis=(0.0, 0.0, 1.0),
                target_pos=0.0,
                target_ke=mc["k_n_m"],
                target_kd=mc["c_ns_m"],
                limit_lower=mc["travel_range_m"][0],
                limit_upper=mc["travel_range_m"][1],
                armature=mc["armature_kg"],
                label=f"sensor_slide_{i:03d}",
            )
        )
        shapes.append(builder.add_shape_sphere(ball, radius=radius, cfg=sc, label=f"sensor_element_{i:03d}"))
        balls.append(ball)
    for i, j in cKDTree(points[:, :2]).query_pairs(2 * radius + 1e-8):
        builder.add_shape_collision_filter_pair(shapes[i], shapes[j])
    return [], shapes, joints, balls


def _attach_rigid_skin(builder, cfg, host, tri):
    import newton

    v = np.unique(tri.reshape(-1, 3), axis=0)
    hull = ConvexHull(v)
    faces = hull.simplices.copy()
    normals = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    flip = np.sum(normals * hull.equations[:, :3], axis=1) < 0
    faces[flip] = faces[flip, ::-1]
    nodes, indices = np.unique(faces, return_inverse=True)
    mesh = newton.Mesh(v[nodes], indices.ravel().astype(np.int32), compute_inertia=False)
    c = cfg["contact"]
    mat = newton.ModelBuilder.ShapeConfig(mu=c["mu"], ke=c["ke_n_m"], kd=c["kd_ns_m"], margin=0.0, density=0.0)
    sid = builder.add_shape_mesh(host, mesh=mesh, cfg=mat, label="sensor_element_000")
    return [], [sid], [], []


def _build_tip_fixture(s, cfg, geometry, device, pad_builder=_attach_native_pad):
    import newton
    import warp as wp

    method = cfg["method"]
    native_cpu = device == "cpu"
    wp.init()
    wp.set_device(device)
    b = newton.ModelBuilder(gravity=0.0)
    host = b.add_link(label="standalone_sensor_host")
    fixed = b.add_joint_fixed(-1, host)
    scene, shapes, joints, balls = pad_builder(b, cfg, host, geometry)
    b.add_articulation([fixed] + joints, label="sensor_articulation")
    body = b.add_link(label="indenter")
    initial = np.array([0.0, 0.0, 0.0014])
    j = b.add_joint_d6(
        -1,
        body,
        parent_xform=wp.transform(initial, wp.quat_identity()),
        linear_axes=[newton.ModelBuilder.JointDofConfig(axis=tuple(ax), target_ke=0.0, target_kd=0.0, limit_lower=-1.0, limit_upper=1.0, effort_limit=1000.0) for ax in np.eye(3)],
        angular_axes=[newton.ModelBuilder.JointDofConfig(axis=(0.0, 0.0, 1.0), target_ke=0.0, target_kd=0.0, limit_lower=-100.0, limit_upper=100.0, effort_limit=1.0)],
        label="indenter_guide",
    )
    b.add_articulation([j], label="indenter_articulation")
    c = cfg["contact"]
    sc = newton.ModelBuilder.ShapeConfig(mu=c["mu"], ke=c["ke_n_m"], kd=c["kd_ns_m"], density=0.05 / (0.01 * 0.008 * 0.002), margin=0.0, has_particle_collision=False)
    if method == "hydroelastic":
        h = cfg["hydroelastic"]
        sc.is_hydroelastic = True
        sc.kh = h["kh_n_m3"]
        sc.sdf_target_voxel_size = h["sdf_target_voxel_size_m"]
        sc.sdf_narrow_band_range = tuple(h["sdf_narrow_band_m"])
    b.add_shape_box(body, hx=0.005, hy=0.004, hz=0.001, cfg=sc, label="target_0")
    m = b.finalize(device=device)
    if balls:
        inertia = m.body_inertia.numpy()
        inverse = m.body_inv_inertia.numpy()
        value = cfg["mechanics"]["rotational_inertia_kg_m2"]
        for bid in balls:
            inertia[bid] = np.eye(3) * value
            inverse[bid] = np.eye(3) / value
        m.body_inertia.assign(inertia)
        m.body_inv_inertia.assign(inverse)
    s0, s1, ctl = m.state(), m.state(), m.control()
    newton.eval_fk(m, m.joint_q, m.joint_qd, s0)
    capacity = 32768 if method == "hydroelastic" else 1024
    if method == "hydroelastic":
        from newton.geometry import HydroelasticSDF
        h = cfg["hydroelastic"]
        pipe = newton.CollisionPipeline(
            m,
            rigid_contact_max=capacity,
            reduce_contacts=False,
            sdf_hydroelastic_config=HydroelasticSDF.Config(output_contact_surface=True, reduce_contacts=False, anchor_contact=False, moment_matching=False, pre_prune_contacts=False, mc_edge_clamp_min=h.get("mc_edge_clamp_min", 0.02), buffer_fraction=h["buffer_fraction"], buffer_mult_iso=h["buffer_mult_iso"], buffer_mult_contact=h["buffer_mult_contact"]),
        )
    else:
        pipe = newton.CollisionPipeline(m, rigid_contact_max=capacity)
    contacts = pipe.contacts()
    solver = newton.solvers.SolverMuJoCo(
        m,
        use_mujoco_cpu=native_cpu,
        use_mujoco_contacts=native_cpu or s.collision_source == "mjwarp",
        solver="newton",
        integrator="implicitfast",
        cone="elliptic",
        iterations=cfg["solver"]["iterations"],
        tolerance=cfg["solver"].get("tolerance", 1e-8),
        ls_tolerance=cfg["solver"].get("ls_tolerance", 0.01),
        nconmax=capacity,
        njmax=4 * capacity,
        skip_visual_only_geoms=False,
        impratio=cfg["solver"]["impratio"],
    )
    requested = cfg["solver"].get("tolerance")
    if requested is not None and not native_cpu:
        solver.mjw_model.opt.tolerance.fill_(float(requested))
    if s.contact_profile == "smooth10um":
        solver.mj_model.geom_solimp[:] = cfg["contact"]["solimp"]
        if not native_cpu:
            values = solver.mjw_model.geom_solimp.numpy()
            values[:] = cfg["contact"]["solimp"]
            solver.mjw_model.geom_solimp.assign(values)
    if method == "hydroelastic":
        configure_isaac("isaac_hydroelastic")
        from isaac_tacforge.backends.hydro_units import install
        h = cfg["hydroelastic"]
        install(solver, contacts, h["effective_pressure_viscosity_n_s_m3"] / (h["kh_n_m3"] * 0.5), dt_s=s.dt_s, tangent_law=h.get("tangent_law", "legacy"))
    qstart = int(m.joint_q_start.numpy()[j])
    vstart = int(m.joint_qd_start.numpy()[j])
    return m, solver, pipe, contacts, s0, s1, ctl, dict(body=body, shape_ids=shapes, qstart=qstart, vstart=vstart)


@_njit(cache=True)
def _tip_box_patch(points: np.ndarray, channel: np.ndarray, center: np.ndarray, rotation: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    weights = np.zeros(count)
    hits = np.zeros(count)
    for i in range(len(points)):
        x = points[i, 0] - center[0]
        y = points[i, 1] - center[1]
        z = points[i, 2] - center[2]
        u = x * rotation[0, 0] + y * rotation[1, 0] + z * rotation[2, 0]
        v = x * rotation[0, 1] + y * rotation[1, 1] + z * rotation[2, 1]
        n = x * rotation[0, 2] + y * rotation[1, 2] + z * rotation[2, 2]
        depth = min(0.005 - abs(u), 0.004 - abs(v), 0.001 - abs(n))
        if n < 0.0 and depth > 0.0:
            weights[channel[i]] += depth
            hits[channel[i]] += 1.0
    return weights, hits


def run_online_sdf(asset: str, out: Path, assets_root: Path | str | None = None, steps: int = 0) -> dict:
    import mujoco

    out = require_fresh_output(out)
    tri, xyz, channels, _ = _load_tip_geometry(asset, assets_root)
    spacing = 0.000125
    points = surface_grid(tri, spacing)
    tree = cKDTree(xyz)
    norm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    front = tri[np.abs(norm[:, 2]) > 0.25 * np.linalg.norm(norm, axis=1)]
    owners = cKDTree(xyz[:, :2]).query(points[:, :2])[1]
    cfg = dict(method="rigid_sdf", solver=dict(iterations=100, tolerance=1e-10, impratio=10), contact=dict(mu=0.5, ke_n_m=1e4, kd_ns_m=140))
    dt = 0.0001
    s = SimpleNamespace(dt_s=dt, collision_source="mujoco", contact_profile="baseline")
    model, solver, _, _, s0, s1, ctl, info = _build_tip_fixture(s, cfg, tri, "cpu", pad_builder=_attach_rigid_skin)
    mm, dd = solver.mj_model, solver.mj_data
    mm.geom_solref[:] = [0.005, 1.0]
    mm.geom_solimp[:] = [0.1, 0.9, 0.0005, 0.5, 2.0]
    if solver.newton_shape_to_mjc_geom is None:
        solver._create_inverse_shape_mapping()
    gids = solver.newton_shape_to_mjc_geom.numpy().ravel()
    skin = gids[info["shape_ids"][0]]
    block = next(i for i in range(mm.ngeom) if "target_0" in mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_GEOM, i))
    body = mm.geom_bodyid[block]
    vid = np.arange(info["vstart"], info["vstart"] + 4)
    qid = np.arange(info["qstart"], info["qstart"] + 4)
    loads = np.zeros(model.joint_dof_count, np.float32)
    release = 0.0
    n = len(xyz)
    window = round(0.005 / dt)
    _tip_box_patch(points, owners, np.zeros(3), np.eye(3), n)
    rows, events = [], []
    start = time.perf_counter()

    expected_steps = round(COMPACT.end / dt)
    total_steps = min(steps, expected_steps) if steps > 0 else expected_steps
    smoke_limited = bool(steps > 0 and total_steps < expected_steps)
    in_window = 0
    win_start_idx = 0
    for k in range(total_steps):
        t = k * dt
        if k % window == 0:
            win_start_idx = k
            win_target = min(window, total_steps - k)
            f, net, surface, volume, count, constraint = np.zeros((n, 3)), np.zeros(3), np.zeros(n), np.zeros(n), 0, np.zeros(3)
            in_window = 0
        in_window += 1
        q = s0.joint_q.numpy()[qid]
        v = s0.joint_qd.numpy()[vid]
        if k == round(COMPACT.unload[0] / dt):
            release = float(q[2])
        loads[vid] = sum(drive_diagonal(t, q, v, release))
        ctl.joint_f.assign(loads)
        s0.clear_forces()
        solver.step(s0, s1, ctl, None, dt)
        s0, s1 = s1, s0
        center = dd.xpos[body]
        rot = dd.xmat[body].reshape(3, 3)
        if k % window == win_target // 2 or k == total_steps - 1:
            pose = np.r_[center, dd.xquat[body][[1, 2, 3, 0]]]
            speed = v.copy()
        force = np.zeros(3)
        for ic, c in enumerate(dd.contact):
            if set(c.geom) != {skin, block}:
                continue
            val = np.zeros(6)
            mujoco.mj_contactForce(mm, dd, ic, val)
            vec = (1.0 if c.geom[1] == skin else -1.0) * (val[:3] @ c.frame.reshape(3, 3))
            if np.linalg.norm(vec) > 1e-12:
                events.append((k, *c.pos, *vec, float(c.dist)))
                force += vec
                count += 1
        constraint += dd.qfrc_constraint[vid[:3]]
        if np.any(force):
            w, hit = _tip_box_patch(points, owners, center, rot, n)
            if not w.any():
                exact, areas = clipped_box_patch(front, tree, center, rot, np.array([0.005, 0.004, 0.001]))
                w = exact.sum(1) / spacing**2
                hit = areas.sum(1) / spacing**2
            if w.sum() > 0.0:
                f += (w[:, None] / w.sum()) * force
            net += force
            surface += hit * spacing**2
            volume += w * spacing**2
        if k % window == window - 1 or (k == total_steps - 1 and (not rows or smoke_limited)):
            w_start = win_start_idx * dt
            w_end = (k + 1) * dt
            t_mid = (k - window // 2 + 1) * dt if in_window == window else 0.5 * (w_start + w_end)
            rows.append((t_mid, w_start, w_end, in_window, pose, speed, f / in_window, net / in_window, surface / in_window, volume / in_window, count, constraint / in_window))

    ts, ts_start, ts_end, nsub, pose, speed, f, target, area, weights, counts, constraint = map(np.asarray, zip(*rows))
    tangent = target[:, :2].sum(1) / np.sqrt(2.0)
    err = np.linalg.norm(target - f.sum(1), axis=1)
    valid = err < 1e-6
    closure = float(abs(target + constraint).max())
    pos_mask = (ts > 0.39) & (ts < 0.54)
    rev_mask = (ts > 0.76) & (ts < 0.90)
    rel_mask = ts > 1.2
    gates = dict(
        loaded_patch=bool(valid.all()),
        forward=bool(pos_mask.any() and np.median(tangent[pos_mask]) > 0.001),
        reverse=bool(rev_mask.any() and np.median(tangent[rev_mask]) < -0.001),
        released=bool(rel_mask.any() and abs(target[rel_mask]).max() < 1e-7),
        constraint=closure < 1e-4,
        compression=bool(f[:, :, 2].max() < 1e-7),
    )
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "signals.npz",
        time_s=ts,
        pose_time_s=ts,
        interval_start_s=ts_start,
        interval_end_s=ts_end,
        window_substeps=nsub.astype(np.int16),
        force_uvn_N=f,
        valid=np.broadcast_to(valid[:, None, None], f.shape),
        taxel_uv_m=xyz[:, :2],
        surface_xyz_m=xyz,
        channel_id=channels,
        object_pose_xyzw=pose,
        object_box_size_m=[0.01, 0.008, 0.002],
        object_velocity_uvnyaw=speed,
        basis_world=np.eye(3),
        outside_force_uvn_N=np.zeros_like(target),
        raw_pad_contact_force_world_N=-target[:, None, :],
        independent_constraint_residual_N=target + constraint,
        cad_patch_taxel_mean_area_m2=area,
        sdf_weight_m3=weights,
        raw_pad_contact_count=counts[:, None],
        axial_target_N=-target[:, 2],
    )
    np.savez_compressed(out / "rigid_contacts.npz", events=events, columns=["substep", "x", "y", "z", "on_sensor_Fu", "on_sensor_Fv", "on_sensor_Fn", "distance_m"])
    meta = dict(
        asset=asset,
        method="online_sdf",
        action="diagonal_slide_reversal",
        source="newton_rigid_online_sdf",
        semantics="estimated",
        physics_backend="newton_mujoco_rigid",
        tactile_mode="online_inprocess_sdf",
        coupling_mode="online_one_way_readout",
        parent_method=None,
        force_side="on_sensor",
        compression_sign="negative_F_n",
        unit="N",
        physical_calibration=False,
        channels=n,
        frames=len(f),
        valid_frames=int(valid.sum()),
        force_residual_peak_N=float(err.max()),
        constraint_error_N=closure,
        steps_executed=total_steps,
        expected_steps=expected_steps,
        simulated_s=total_steps * dt,
        full_duration_s=COMPACT.end,
        run_mode="smoke" if smoke_limited else "full",
        smoke_limited=smoke_limited,
        physics_dt_s=dt,
        quadrature_pitch_m=spacing,
        wall_s=time.perf_counter() - start,
    )
    if smoke_limited:
        smoke_checks = dict(
            has_frames=len(f) >= 1,
            finite_outputs=bool(np.isfinite(f).all() and np.isfinite(pose).all()),
            loaded_patch=gates["loaded_patch"],
            constraint=gates["constraint"],
            compression=gates["compression"],
        )
        meta.update(smoke_checks=smoke_checks, smoke_passed=all(smoke_checks.values()), full_physical_acceptance=False, passed=False)
    else:
        full_ok = all(gates.values())
        meta.update(checks=gates, full_physical_acceptance=full_ok, passed=full_ok)
    (out / "source.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run_native(asset: str, method: str, out: Path, assets_root: Path | str | None = None, steps: int = 0) -> dict:
    if asset not in ("digit", "dp_s2015"):
        raise ValueError("For universa80 spring_balls/hydroelastic use benchmark_v4.tools.friction_demos or continuum_friction.")
    out = require_fresh_output(out)
    tri, geom, channels, geom_hash = _load_tip_geometry(asset, assets_root)
    geometry = {"surface_triangles_m": tri, "surface_xyz_m": geom, "channel_id": channels}
    mapper = FaceMap(geom[:, :2])
    cfg = hydro_tip_profile() if method == "hydroelastic" else spring_profile()
    hydro = method == "hydroelastic"
    dt = cfg["solver"]["dt_s"]
    device = "cuda:0" if hydro else "cpu"
    s = SimpleNamespace(dt_s=dt, collision_source="newton" if hydro else "mujoco", contact_profile="baseline" if hydro else "smooth10um")
    m, solver, pipe, contacts, s0, s1, ctl, info = _build_tip_fixture(s, cfg, geometry, device)
    if not hydro:
        import mujoco
        solver.mj_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_WARMSTART)
    vid = np.arange(info["vstart"], info["vstart"] + 4)
    qid = np.arange(info["qstart"], info["qstart"] + 4)
    control = np.zeros(m.joint_dof_count, dtype=np.float32)
    release_z = 0.0
    times, arrays, poses, wrench, residual, moments, speeds, springs = [], [], [], [], [], [], [], []
    start = time.monotonic()
    expected_steps = round(COMPACT.end / dt)
    total_steps = min(steps, expected_steps) if steps > 0 else expected_steps
    smoke_limited = bool(steps > 0 and total_steps < expected_steps)

    for k in range(total_steps):
        t = k * dt
        q = s0.joint_q.numpy()[qid].astype(float)
        v = s0.joint_qd.numpy()[vid].astype(float)
        if k == round(COMPACT.unload[0] / dt):
            release_z = float(q[2])
        control[vid] = sum(drive_diagonal(t, q, v, release_z))
        ctl.joint_f.assign(control)
        s0.clear_forces()
        sample = k % round(0.005 / dt) == 0
        if sample:
            poses.append(s0.body_q.numpy()[info["body"]].copy())
            speeds.append(v.copy())
            if not hydro:
                springs.append(s0.joint_q.numpy()[: len(geom)].copy())
        if hydro:
            pipe.collide(s0, contacts)
        solver.step(s0, s1, ctl, contacts, dt)
        if sample:
            nx = solved_tip_contacts(solver)
            forces = np.zeros((len(geom), 3))
            net = np.zeros(3)
            torque = np.zeros(3)
            active = [row for row in nx if np.any(row[3])]
            if active:
                pos = np.asarray([a[1] for a in active])
                f_act = np.asarray([a[3] for a in active])
                tor = np.asarray([a[4] for a in active])
                net = f_act.sum(0)
                torque = (np.cross(pos - poses[-1][:3], f_act) + tor).sum(0)
                if hydro:
                    surface = pipe.hydroelastic_sdf.get_contact_surface()
                    nf = int(surface.face_contact_count.numpy()[0])
                    if nf > surface.max_num_face_contacts or nf == 0:
                        raise ValueError("Invalid native hydro surface count")
                    tri_s = surface.contact_surface_point[: 3 * nf].numpy().reshape(-1, 3, 3)
                    dist, idx = cKDTree(tri_s.mean(1)).query(pos)
                    if dist.max() > 1e-5 or len(np.unique(idx)) != len(idx):
                        raise ValueError("Hydro contact-face mismatch")
                    mapper.assign(tri_s[idx], f_act, forces)
                else:
                    np.add.at(forces, [a[0] for a in active], f_act)
            target = solver.mjw_data.qfrc_constraint.numpy()[0, vid[:3]] if hydro else solver.mj_data.qfrc_constraint[vid[:3]]
            times.append(t)
            arrays.append(forces)
            wrench.append(net)
            moments.append(torque)
            residual.append(target.copy() + net)
        s0, s1 = s1, s0

    f_arr, times_arr, net_arr = np.asarray(arrays), np.asarray(times), np.asarray(wrench)
    tangent = net_arr[:, :2].sum(axis=1) / np.sqrt(2.0)
    pos_mask = (times_arr > 0.39) & (times_arr < 0.54)
    rev_mask = (times_arr > 0.76) & (times_arr < 0.90)
    rel_mask = times_arr > 1.2
    checks = dict(
        positive_N=float(np.median(tangent[pos_mask])) if pos_mask.any() else None,
        reverse_N=float(np.median(tangent[rev_mask])) if rev_mask.any() else None,
        unloaded_N=float(np.abs(net_arr[rel_mask]).max()) if rel_mask.any() else None,
        force_partition_max_N=float(abs(f_arr.sum(1) - net_arr).max()),
        independent_constraint_max_error_N=float(np.abs(residual).max()),
        wall_s=time.monotonic() - start,
    )
    out.mkdir(parents=True, exist_ok=True)
    save_dict = dict(
        time_s=times_arr,
        pose_time_s=times_arr,
        force_uvn_N=f_arr,
        object_pose_xyzw=poses,
        object_box_size_m=[0.01, 0.008, 0.002],
        valid=np.ones_like(f_arr, dtype=bool),
        taxel_uv_m=geom[:, :2],
        surface_xyz_m=geom,
        channel_id=channels,
        outside_force_uvn_N=np.zeros_like(net_arr),
        basis_world=np.eye(3),
        source_wrench_uvn=np.c_[net_arr, moments],
        object_velocity_uvnyaw=speeds,
        independent_constraint_residual_N=residual,
    )
    if not hydro:
        save_dict["spring_q_m"] = springs
    np.savez_compressed(out / "signals.npz", **save_dict)
    meta = dict(
        asset=asset,
        method=method,
        action="diagonal_slide_reversal",
        source="newton_native",
        semantics="native",
        force_side="on_sensor",
        compression_sign="negative_F_n",
        unit="N",
        geometry_sha256=geom_hash,
        physics_dt_s=dt,
        channels=len(geom),
        frames=len(f_arr),
        steps_executed=total_steps,
        expected_steps=expected_steps,
        simulated_s=total_steps * dt,
        full_duration_s=COMPACT.end,
        run_mode="smoke" if smoke_limited else "full",
        smoke_limited=smoke_limited,
        physical_calibration=False,
    )
    if smoke_limited:
        smoke_checks = dict(
            has_frames=len(f_arr) >= 1,
            finite_outputs=bool(np.isfinite(f_arr).all()),
            force_partition=checks["force_partition_max_N"] < 1e-7,
            independent_constraint=checks["independent_constraint_max_error_N"] < 1e-4,
        )
        meta.update(checks=checks, smoke_checks=smoke_checks, smoke_passed=all(smoke_checks.values()), full_physical_acceptance=False, passed=False)
    else:
        full_ok = bool(
            checks["positive_N"] is not None
            and checks["positive_N"] > 0.001
            and checks["reverse_N"] is not None
            and checks["reverse_N"] < -0.001
            and checks["unloaded_N"] is not None
            and checks["unloaded_N"] < 1e-5
            and checks["force_partition_max_N"] < 1e-7
            and checks["independent_constraint_max_error_N"] < 1e-4
        )
        meta.update(checks=checks, full_physical_acceptance=full_ok, passed=full_ok)
    (out / "source.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run(asset: str, method: str, out: Path, assets_root: Path | str | None = None, steps: int = 0) -> dict:
    if method == "online_sdf":
        return run_online_sdf(asset, out, assets_root=assets_root, steps=steps)
    if method in ("spring_balls", "hydroelastic"):
        return run_native(asset, method, out, assets_root=assets_root, steps=steps)
    raise ValueError(f"Unsupported tip method: {method}")
