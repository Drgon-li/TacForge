"""Advance one free-cylinder grasp and compute signed 3-axis online CAD-SDF forces."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from benchmark_v4.actuators.online_fixtures import build_fixture
from benchmark_v4.actuators.paths import require_fresh_output
from benchmark_v4.actuators.sdf_math import _njit, fit_cones, refine_cylinder_edge


@_njit(cache=True)
def cylinder_footprint(
    points: np.ndarray,
    areas: np.ndarray,
    owners: np.ndarray,
    count: int,
    A: np.ndarray,
    offset: np.ndarray,
    radius: float,
    half: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = np.zeros(count)
    area = np.zeros(count)
    normals = np.zeros((count, 3))
    for i in range(len(points)):
        x = offset[0] + points[i, 0] * A[0, 0] + points[i, 1] * A[1, 0] + points[i, 2] * A[2, 0]
        if abs(x) >= radius:
            continue
        y = offset[1] + points[i, 0] * A[0, 1] + points[i, 1] * A[1, 1] + points[i, 2] * A[2, 1]
        r2 = x * x + y * y
        if r2 >= radius * radius:
            continue
        z = offset[2] + points[i, 0] * A[0, 2] + points[i, 1] * A[1, 2] + points[i, 2] * A[2, 2]
        depth = min(radius - np.sqrt(r2), half - abs(z))
        if depth > 0.0:
            weight = areas[i] * depth
            ch = owners[i]
            w[ch] += weight
            area[ch] += areas[i]
            radial = np.sqrt(r2)
            if radius - radial <= half - abs(z):
                normals[ch, 0] += weight * x / max(radial, 1e-12)
                normals[ch, 1] += weight * y / max(radial, 1e-12)
            else:
                normals[ch, 2] += weight * np.sign(z)
    return w, area, normals


def cylinder_rim_normal(
    position: np.ndarray,
    solver_axis: np.ndarray,
    radius: float,
    half_height: float,
    contact_distance: float,
) -> np.ndarray | None:
    """Select a normal of the true cylinder at its sharp rim using the rigid witness."""
    radial_distance = float(np.linalg.norm(position[:2]))
    if radial_distance < 1e-12:
        return None
    tolerance = max(2e-6, abs(contact_distance))
    if max(abs(radial_distance - radius), abs(abs(position[2]) - half_height)) > tolerance:
        return None
    radial = np.r_[position[:2] / radial_distance, 0.0]
    cap = np.array([0.0, 0.0, np.sign(position[2])])
    projected = max(0.0, float(radial @ solver_axis)) * radial + max(0.0, float(cap @ solver_axis)) * cap
    length = float(np.linalg.norm(projected))
    if length < np.cos(np.deg2rad(5.0)):
        return None
    return projected / length


def run(asset: str, out: Path, assets_root: Path | str | None = None, max_windows: int = 0, steps: int = 0) -> dict:
    import mujoco as mj

    out = require_fresh_output(out)
    w = build_fixture(asset, assets_root)
    mm = w.solver.mj_model
    dd = w.solver.mj_data
    names = w.model.body_label
    body_ids = [
        next(j for n in (name, name.replace("/", "_"), name.split("/")[-1]) if (j := mj.mj_name2id(mm, mj.mjtObj.mjOBJ_BODY, n)) >= 0)
        for name in names
    ]
    sensor_geom = getattr(w, "geom_pad_map", {int(g): k for k, g in enumerate(w.pads)})
    regions = w.regions
    ns = len(regions)
    count = sum(len(p.channels) for p in regions)
    site_basis = np.zeros((count, 3, 3))
    uv = np.zeros((count, 2))
    pid = np.zeros(count, int)
    for k, p in enumerate(regions):
        site_basis[p.channels] = p.bases
        uv[p.channels] = p.uv
        pid[p.channels] = k
    pad_bodies = np.array([mm.geom_bodyid[g] for g in w.pads])
    if hasattr(w, "host_bodies"):
        pad_bodies = np.asarray(body_ids)[w.host_bodies]
    dt = getattr(w, "dt", 0.00025)
    stride = round(0.005 / dt)
    full_windows = round(w.duration / 0.005)
    expected_steps = full_windows * stride
    windows = full_windows
    if steps > 0:
        windows = min(windows, max(1, (steps + stride - 1) // stride))
    if max_windows > 0:
        windows = min(windows, max_windows)
    timestamp = time.perf_counter()
    records = []
    events = []
    channel_load = np.zeros(ns)
    resolve_rim = asset == "o10"
    rim_events = []
    rim_windows = []
    steps_executed = 0

    for j in range(windows):
        substeps = min(stride, steps - steps_executed) if steps > 0 else stride
        if substeps <= 0:
            break
        w_start = steps_executed * dt
        normals = np.zeros((count, 3))
        mu_pad = np.zeros(ns)
        weights = np.zeros(count)
        areas = np.zeros(count)
        target = np.zeros((ns, 3))
        rim_axes = np.zeros_like(normals)
        rim_weight = np.zeros(count)
        total = np.zeros(3)
        other = np.zeros(3)
        floor = np.zeros(3)
        counts = np.zeros(ns, int)
        t = j * 0.005
        phase = w.phase(t + 0.0025)
        w.control(t, channel_load)
        for k in range(substeps):
            steps_executed += 1
            w.s0.clear_forces()
            w.solver.step(w.s0, w.s1, w.ctl, None, dt)
            w.s0, w.s1 = w.s1, w.s0
            pos = dd.xpos[pad_bodies]
            pr = dd.xmat[pad_bodies].reshape(-1, 3, 3)
            center = dd.geom_xpos[w.load]
            R = dd.geom_xmat[w.load].reshape(3, 3)
            if getattr(w, "cylinder_body_frame", False):
                ob = mm.geom_bodyid[w.load]
                center = dd.xpos[ob]
                R = dd.xmat[ob].reshape(3, 3) @ w.geom_rotation
            if k == substeps // 2:
                pose = np.c_[dd.xpos[body_ids], dd.xquat[body_ids][:, [1, 2, 3, 0]]]
                basis = pr.copy()
                op = np.r_[center, Rotation.from_matrix(R).as_quat()]
            loads = np.zeros((ns, 3))
            touch = {}
            rim_by_pad = {}
            normal_force = np.zeros(ns)
            for ic, c in enumerate(dd.contact):
                a, b = map(int, c.geom)
                if w.load not in (a, b):
                    continue
                g = a if b == w.load else b
                sign = 1.0 if b == w.load else -1.0
                val = np.zeros(6)
                mj.mj_contactForce(mm, dd, ic, val)
                if val[0] < 1e-12:
                    continue
                F = sign * val[:3] @ c.frame.reshape(3, 3)
                total += F
                i = sensor_geom.get(g, -1)
                if i >= 0:
                    p = regions[i]
                    local = (c.pos - pos[i]) @ pr[i]
                    near = p.tree.query(local)[1]
                    if sign * c.frame[:3] @ pr[i] @ p.bases[near, :, 2] <= getattr(w, "front_cos", 0.15):
                        i = -1
                if i < 0:
                    other += F
                    if g in w.floors:
                        floor += F
                else:
                    loads[i] -= F
                    counts[i] += 1
                    touch[i] = local
                    mu_pad[i] = max(mu_pad[i], float(min(c.friction[:2])))
                    if resolve_rim:
                        normal_force[i] += val[0]
                        position = (c.pos - center) @ R
                        witness_axis = (-sign * c.frame[:3]) @ R
                        rim_axis = cylinder_rim_normal(position, witness_axis, w.radius, w.half, float(c.dist))
                        if rim_axis is not None:
                            rim_by_pad.setdefault(i, []).append((val[0], rim_axis))
                            rim_events.append((j * stride + k, i, *position, *witness_axis, *rim_axis, val[0], float(c.dist)))
                events.append((j * stride + k, g, i, *c.pos, *F, float(c.dist)))
            for i in touch:
                p = regions[i]
                n = len(p.channels)
                A = pr[i].T @ R
                offset = (pos[i] - center) @ R
                wt, ar, axis = cylinder_footprint(p.samples, p.areas, p.owner, n, A, offset, w.radius, w.half)
                if not wt.any():
                    wt, ar, axis = cylinder_footprint(p.vertices, p.v_area, p.v_owner, n, A, offset, w.radius, w.half)
                if not wt.any():
                    wt, ar = refine_cylinder_edge(p, A, offset, w.radius, w.half)
                    point = touch[i] @ A + offset
                    radial = float(np.linalg.norm(point[:2]))
                    outward = (
                        np.r_[point[:2] / max(radial, 1e-12), 0.0]
                        if w.radius - radial < w.half - abs(point[2])
                        else np.array([0.0, 0.0, np.sign(point[2])])
                    )
                    axis = wt[:, None] * outward
                normals[p.channels] += axis @ A.T
                if i in rim_by_pad:
                    direction = sum(load * vec for load, vec in rim_by_pad[i]) / normal_force[i]
                    fraction = sum(load for load, _ in rim_by_pad[i]) / normal_force[i]
                    rim_axes[p.channels] += (fraction * (-axis) + wt[:, None] * direction) @ A.T
                    rim_weight[p.channels] += wt * fraction
                weights[p.channels] += wt
                areas[p.channels] += ar
            target += loads

        normal_unit = np.divide(normals, np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30))
        force = np.zeros((count, 3))
        res = np.zeros((ns, 3))
        valid = np.ones(ns, bool)
        for i, p in enumerate(regions):
            ch = p.channels
            coef = weights[ch].copy()
            fhost = (target[i] / substeps) @ basis[i]
            compress = -(p.bases[:, :, 2] @ fhost)
            coef[compress < 0] = 0.0
            if coef.sum() > 0.0:
                local = fit_cones(coef, normal_unit[ch], fhost, float(mu_pad[i]))
                if rim_weight[ch].any() and np.linalg.norm(local.sum(0) - fhost) > 0.0001:
                    candidate = normals[ch] + rim_axes[ch]
                    candidate /= np.maximum(np.linalg.norm(candidate, axis=1, keepdims=True), 1e-30)
                    trial = fit_cones(coef, candidate, fhost, float(mu_pad[i]))
                    if np.linalg.norm(trial.sum(0) - fhost) < np.linalg.norm(local.sum(0) - fhost):
                        normal_unit[ch] = candidate
                        local = trial
                        rim_windows.append((j, i))
                force[ch] = np.einsum("ci,cij->cj", local, p.bases)
                res[i] = (local.sum(0) - fhost) @ basis[i].T
            else:
                res[i] = -target[i] / substeps
            valid[i] = (not np.any(target[i]) or coef.sum() > 0.0) and np.linalg.norm(res[i]) < 0.05
        w.table_force = float(floor[2] / substeps)
        channel_load = np.bincount(pid, weights=-force[:, 2], minlength=ns)
        w_end = steps_executed * dt
        t_mid = t + 0.0025 if substeps == stride else 0.5 * (w_start + w_end)
        records.append(
            (
                t_mid,
                w_start,
                w_end,
                substeps,
                phase,
                pose,
                op,
                basis,
                force.astype(np.float32),
                target / substeps,
                total / substeps,
                other / substeps,
                floor / substeps,
                counts,
                weights,
                areas / substeps,
                res,
                valid,
                normal_unit.astype(np.float32),
                mu_pad,
            )
        )

    t, t_ws, t_we, nsub, phase, pose, op, B, f, raw, total, other, floor, ct, wt, area, res, valid, normals, mu_pad = map(np.asarray, zip(*records))
    hold = np.isin(phase, ["hold", "lift_hold", "palm_hold"])
    smoke_limited = bool(steps_executed < expected_steps)
    mass = w.mass
    mg = mass * 9.81
    out.mkdir(parents=True, exist_ok=True)
    data = dict(
        sdf_normal_in_link=normals,
        mu_by_pad=mu_pad,
        taxel_basis_pad=site_basis,
        time_s=t,
        phase=phase,
        pose_time_s=t,
        window_start_s=t_ws,
        window_end_s=t_we,
        window_substeps=nsub.astype(np.int16),
        body_names=names,
        body_pose_xyzw=pose,
        object_pose_xyzw=op,
        object_mass_kg=mass,
        object_radius_m=w.radius,
        object_height_m=2 * w.half,
        pad_index=pid,
        taxel_uv_m=uv,
        channel_id=np.arange(count),
        force_uvn_N=f,
        valid=np.broadcast_to(valid[:, pid, None], f.shape),
        raw_pad_contact_force_world_N=-raw,
        other_object_force_world_N=other,
        raw_other_force_world_N=other - floor,
        all_object_force_world_N=total,
        support_normal_force_N=floor[:, 2],
        raw_support_force_world_N=floor,
        cad_patch_taxel_mean_area_m2=area,
        sdf_weight_m3_sum_substeps=wt,
        status_by_pad=(~valid).astype(int),
        raw_pad_contact_count=ct,
        patch_force_residual_world_N=res,
    )
    if asset == "tesollo_dex01":
        data.update(pad_basis_world=B, taxel_basis_pad=site_basis, taxel_chart_pixel=w.pixels)
    else:
        data["basis_world"] = B[:, pid] @ site_basis
    if asset == "op3":
        frames = np.broadcast_to(np.eye(4), (len(t), ns, 4, 4)).copy()
        for i, p in enumerate(regions):
            host = pose[:, w.host_bodies[i], :3]
            frames[:, i, :3, 3] = host + np.einsum("tij,j->ti", B[:, i], p.origin)
            frames[:, i, :3, :3] = B[:, i] @ p.bases[0]
        data.update(world_from_sensor=frames, basis_world=frames[:, :, :3, :3])
    if resolve_rim:
        data["rim_normal_window_pad"] = np.array(rim_windows, dtype=int).reshape(-1, 2)
        np.savez_compressed(
            out / "rim_witnesses.npz",
            events=np.array(rim_events).reshape(-1, 13),
            columns=["substep", "pad", "object_x", "object_y", "object_z", "witness_nx", "witness_ny", "witness_nz", "rim_nx", "rim_ny", "rim_nz", "normal_force_N", "distance_m"],
        )
    np.savez_compressed(out / "signals.npz", **data)
    np.savez_compressed(
        out / "rigid_contacts.npz",
        events=events,
        columns=["substep", "geom_id", "region", "x", "y", "z", "on_object_Fx", "on_object_Fy", "on_object_Fz", "distance"],
        dt_s=dt,
    )

    meta: dict = dict(
        asset=asset,
        action="palm_hold" if asset == "leap_uskin" else "cylinder_grasp",
        method="online_sdf",
        source="newton_rigid_online_sdf",
        physics_backend="newton_mujoco_rigid",
        parent_method=None,
        tactile_mode="online_inprocess_sdf",
        coupling_mode="online_one_way_readout",
        semantics="estimated",
        force_side="on_sensor",
        compression_sign="negative_F_n",
        unit="N",
        channels=count,
        frames=len(t),
        valid_frames=int(valid.all(1).sum()),
        residual_peak_N=float(np.linalg.norm(res, axis=-1).max()),
        physics_dt_s=dt,
        steps_executed=steps_executed,
        expected_steps=expected_steps,
        simulated_s=steps_executed * dt,
        full_duration_s=float(w.duration),
        run_mode="smoke" if smoke_limited else "full",
        smoke_limited=smoke_limited,
        wall_s=time.perf_counter() - timestamp,
        physical_calibration=False,
    )
    if smoke_limited or not hold.any():
        smoke_checks = dict(
            has_frames=len(t) >= 1,
            finite_outputs=bool(np.isfinite(f).all() and np.isfinite(op).all()),
            loaded_patch=bool(valid.all()),
            partition=bool(abs(total + raw.sum(1) - other).max() < 1e-8),
            compression=bool(f[:, :, 2].max() < 1e-7),
        )
        meta.update(
            smoke_checks=smoke_checks,
            smoke_passed=all(smoke_checks.values()),
            full_physical_acceptance=False,
            passed=False,
        )
    else:
        err = float(np.linalg.norm(total[hold].mean(0) - [0.0, 0.0, mg]) / mg)
        paderr = float(np.linalg.norm(-raw[hold].sum(1).mean(0) - [0.0, 0.0, mg]) / mg)
        drift = float(1000 * np.linalg.norm(np.ptp(op[hold, :3], axis=0)))
        lift = float(1000 * (op[hold, 2].min() - op[0, 2]))
        fraction = float(np.linalg.norm(raw[hold], axis=2).sum(1).mean() / mg)
        gates = dict(
            hold_pad_force_residual=bool(np.percentile(np.linalg.norm(res[hold], axis=-1), 95) < 0.005),
            loaded_patch=bool(valid.all()),
            partition=bool(abs(total + raw.sum(1) - other).max() < 1e-8),
            compression=bool(f[:, :, 2].max() < 1e-7),
            held=bool(op[hold, 2].min() > 0.08 if asset == "leap_uskin" else lift > (5 if asset in ("op3", "tesollo_dex01") else 30)),
            stable=drift < (5 if asset == "leap_uskin" else 3),
            weight_balance=err < 0.05,
            support_clear=bool(abs(floor[hold]).max() < 0.01),
            pad_contact=fraction > 0.1,
            release=bool(asset == "leap_uskin" or abs(f[-10:]).max() < 0.02),
        )
        if asset == "o10" and (phase == "settle_released").any():
            end_m = phase == "settle_released"
            tilt = np.arccos(np.clip(Rotation.from_quat(op[end_m, 3:]).as_matrix()[:, 2, 2], -1.0, 1.0))
            bottom = op[end_m, 2] - w.half * np.cos(tilt) - w.radius * np.sin(tilt)
            gates.update(
                placed=bool(np.max(np.abs(bottom)) < 0.001 and np.max(tilt) < np.deg2rad(15.0)),
                at_rest=bool(np.linalg.norm(np.diff(op[end_m, :3], axis=0), axis=1).max() / 0.005 < 0.01),
                table_support=bool(abs(floor[end_m, 2].mean() / mg - 1.0) < 0.05),
            )
        full_ok = all(gates.values())
        meta.update(
            checks=gates,
            full_physical_acceptance=full_ok,
            passed=full_ok,
            hold_drift_mm=drift,
            hold_lift_mm=lift,
            hold_weight_error_relative=err,
            hold_pad_only_weight_error_relative=paderr,
            hold_other_N=other[hold].mean(0).tolist(),
        )
    (out / "source.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
