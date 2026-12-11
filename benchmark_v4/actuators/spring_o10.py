"""Articulated O10 USD and free cylinder with 167 native V4.1 spring taxels."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from benchmark_v4.actuators.o10_surface import O10Pad, load_o10_config
from benchmark_v4.actuators.paths import asset_dir, require_fresh_output
from benchmark_v4.actuators.registry import spring_profile


def run(out: Path, limit: int = 0, assets_root: Path | str | None = None) -> dict | None:
    import mujoco
    import newton
    from pxr import Usd, UsdPhysics

    out = require_fresh_output(out)
    o10_dir = asset_dir("o10", assets_root)
    c, hand, scene = load_o10_config(o10_dir, "cylinder")
    calibration = spring_profile()
    pads = [O10Pad(s) for s in hand["surfaces"]]
    balls = [b for s in hand["surfaces"] for b in s["balls"]]

    stage = Usd.Stage.Open(str(scene))
    stage.SetEditTarget(stage.GetSessionLayer())
    UsdPhysics.Joint(stage.GetPrimAtPath("/World/WristSlide")).GetExcludeFromArticulationAttr().Set(False)
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    b.add_usd(stage, load_visual_shapes=False)
    bodies = {n.split("/")[-1]: i for i, n in enumerate(b.body_label)}
    lookup = {n: i for i, n in enumerate(b.body_label)}
    for path, i in lookup.items():
        rel = stage.GetPrimAtPath(path).GetRelationship("physics:filteredPairs")
        for other in rel.GetTargets() if rel else ():
            if str(other) in lookup:
                for si in b.body_shapes[i]:
                    for sj in b.body_shapes[lookup[str(other)]]:
                        b.add_shape_collision_filter_pair(si, sj)
    joints = {n.split("/")[-1]: i for i, n in enumerate(b.joint_label)}
    refs = hand["controls"]

    def targets(cmd):
        ret = {name: cmd[key] for key, name in refs["ACTIVE_JOINT"].items()}
        ret.update({name: cmd[key] * ratio for name, (key, ratio) in refs["COUPLED"].items()})
        return ret

    for name, val in targets(c["initial_active"]).items():
        b.joint_q[b.joint_q_start[joints[name]]] = val
    for j, ball in enumerate(balls):
        dof = b.joint_qd_start[joints[f"spring_{j:03d}"]]
        k = calibration["mechanics"]["k_n_m"]
        b.joint_target_ke[dof] = k
        b.joint_target_kd[dof] = 2 * 0.85 * np.sqrt(k * (ball["mass"] + ball["armature"]))
        b.joint_limit_lower[dof], b.joint_limit_upper[dof] = calibration["mechanics"]["travel_range_m"]

    model = b.finalize(device="cpu")
    s0, s1 = model.state(), model.state()
    ctl = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    solver = newton.solvers.SolverMuJoCo(
        model,
        use_mujoco_cpu=True,
        use_mujoco_contacts=True,
        integrator="implicitfast",
        cone="elliptic",
        impratio=10.0,
        iterations=100,
        skip_visual_only_geoms=False,
    )
    mm = solver.mj_model
    dt = 0.0001
    if solver.newton_shape_to_mjc_geom is None:
        solver._create_inverse_shape_mapping()
    gmap = solver.newton_shape_to_mjc_geom.numpy().ravel()
    by_geom = np.full(mm.ngeom, -1)
    for i in range(len(balls)):
        for sid in b.body_shapes[bodies[f"Taxel_{i:03d}"]]:
            g = int(gmap[sid])
            if g >= 0:
                by_geom[g] = i
                mm.geom_priority[g] = 1
                mm.geom_solref[g] = [0.0006, 1.0]
                mm.geom_solimp[g] = calibration["contact"]["solimp"]
    obj = bodies["Object"]
    object_geoms = set(gmap[b.body_shapes[obj]].tolist())
    floor = {int(gmap[i]) for i, n in enumerate(b.shape_label) if "Floor" in n}
    pad_host = [bodies[p.parent] for p in pads]
    counts = [p.count for p in pads]
    offsets = np.r_[0, np.cumsum(counts)]
    pad_ids = np.repeat(np.arange(len(pads)), counts)
    position = ctl.joint_target_pos.numpy().copy()

    tick = 0
    region = np.zeros(6)
    wrist = 0.0
    cmd = c["initial_active"].copy()
    pre = c["pregrasp"]
    controls = c["controller"]
    keys = controls["finger_inputs"]
    angles = np.array([pre[k] for k in keys], dtype=np.float64)
    rows = []
    last = ""
    mass = float(c["object"]["mass"])

    for phase, duration in c["segments"]:
        start = cmd.copy()
        clear = pre.copy()
        for key in keys:
            clear[key] = max(c["initial_active"][key], pre[key] - 0.005 / c["gap_slope_m_per_rad"][key])
        for sub in range(round(duration / dt)):
            if tick % 50 == 0:
                T = min(1.0, (sub + 1) * dt / duration)
                u = T * T * (3.0 - 2.0 * T)
                if phase == "preclose":
                    cmd = {k: c["initial_active"][k] + u * (pre[k] - c["initial_active"][k]) for k in pre}
                elif phase in ("close", "grip_hold", "lift", "hold", "place"):
                    goal = np.asarray(controls["region_targets_N"]) * 1.45
                    rate = np.clip(controls["gain_rad_per_N_s"] * (goal - region[:5]), *controls["speed_limit_rad_s"])
                    approach = [min(controls["speed_limit_rad_s"][1], controls["approach_speed_m_s"] / c["gap_slope_m_per_rad"][k]) for k in keys]
                    rate = np.where(region[:5] < 0.1, approach, rate)
                    if phase in ("lift", "hold", "place"):
                        rate = np.where((rate < 0) & (region[:5] < 1.5 * goal), 0.0, rate)
                    angles = np.clip(angles + 0.005 * rate, controls["active_lower_rad"], controls["active_upper_rad"])
                    cmd.update(zip(keys, angles))
                elif phase == "release":
                    cmd = {k: start[k] + u * (clear[k] - start[k]) for k in start}
                elif phase == "retreat":
                    v = float(np.clip((T - 0.4) / 0.6, 0.0, 1.0))
                    v = v * v * (3.0 - 2.0 * v)
                    cmd = {k: clear[k] + v * (c["initial_active"][k] - clear[k]) for k in clear}
                elif phase == "settle_released":
                    cmd = c["initial_active"].copy()
                if phase == "lift":
                    wrist = c["motion"]["lift_height_m"] * u
                if phase == "place":
                    wrist = c["motion"]["lift_height_m"] * (1.0 - u)
                if phase == "retreat":
                    wrist = c["motion"]["withdraw_height_m"] * u
                for n, val in (targets(cmd) | {"WristSlide": wrist}).items():
                    position[b.joint_qd_start[joints[n]]] = val
                ctl.joint_target_pos.assign(position)
                cell_sum = np.zeros((167, 3), dtype=np.float64)
                other_sum = np.zeros(3, dtype=np.float64)
                floor_sum = np.zeros(3, dtype=np.float64)
                all_sum = np.zeros(3, dtype=np.float64)
                win_start_tick = tick
                win_steps = 0
                q = s0.body_q.numpy().copy()
                bases = np.stack([Rotation.from_quat(q[host, 3:]).as_matrix() @ p.basis for host, p in zip(pad_host, pads)])
            if tick % 50 == 25:
                q = s0.body_q.numpy().copy()
                bases = np.stack([Rotation.from_quat(q[host, 3:]).as_matrix() @ p.basis for host, p in zip(pad_host, pads)])
            s0.clear_forces()
            solver.step(s0, s1, ctl, None, dt)
            s0, s1 = s1, s0
            for i, ct in enumerate(solver.mj_data.contact):
                g0, g1 = int(ct.geom[0]), int(ct.geom[1])
                if g0 not in object_geoms and g1 not in object_geoms:
                    continue
                ow = 1.0 if g1 in object_geoms else -1.0
                g = g0 if ow == 1.0 else g1
                raw = np.zeros(6)
                mujoco.mj_contactForce(mm, solver.mj_data, i, raw)
                world = ow * (ct.frame.reshape(3, 3).T @ raw[:3])
                all_sum += world
                if g in floor:
                    floor_sum += world
                ch = int(by_geom[g])
                if ch >= 0:
                    cell_sum[ch] -= world
                else:
                    other_sum += world
            win_steps += 1
            tick += 1
            hit_limit = bool(limit and tick >= limit)
            if tick % 50 == 0 or (hit_limit and win_steps > 0):
                vec = np.einsum("ci,cij->cj", cell_sum, bases[pad_ids]) / float(win_steps)
                region = np.add.reduceat(np.maximum(0.0, -vec[:, 2]), offsets[:-1])
                w_start = win_start_tick * dt
                w_end = tick * dt
                t_mid = (tick - 25) * dt if win_steps == 50 else 0.5 * (w_start + w_end)
                rows.append((t_mid, w_start, w_end, win_steps, phase, q, vec, bases, other_sum / float(win_steps), all_sum / float(win_steps), floor_sum / float(win_steps)))
                last = phase
                win_steps = 0
            if hit_limit:
                break
        if limit and tick >= limit:
            break

    full_steps = sum(round(dur / dt) for _, dur in c["segments"])
    smoke_limited = bool(limit and tick < full_steps)
    t_arr, ts_arr, te_arr, nsub_arr, ph_arr, q_arr, f_arr, bases_arr, oth_arr, all_arr, fl_arr = map(np.asarray, zip(*rows))
    hold = ph_arr == "hold"
    local = np.concatenate([np.array([ball["display_xy"] for ball in s["balls"]]) for s in hand["surfaces"]])
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "signals.npz",
        time_s=t_arr,
        pose_time_s=t_arr,
        window_start_s=ts_arr,
        window_end_s=te_arr,
        window_substeps=nsub_arr.astype(np.int16),
        phase=ph_arr,
        force_uvn_N=f_arr,
        valid=np.ones(f_arr.shape, bool),
        body_pose_xyzw=q_arr,
        body_names=model.body_label,
        object_pose_xyzw=q_arr[:, obj],
        object_mass_kg=mass,
        object_radius_m=c["object"]["radius"],
        object_height_m=c["object"]["height"],
        channel_id=np.arange(len(balls)),
        pad_index=pad_ids,
        taxel_uv_m=local,
        basis_world=bases_arr,
        other_object_force_world_N=oth_arr,
        all_object_force_world_N=all_arr,
        support_normal_force_N=fl_arr[:, 2],
    )
    closure = float(abs(oth_arr - np.einsum("tci,tcji->tj", f_arr, bases_arr[:, pad_ids]) - all_arr).max())
    meta: dict = dict(
        asset="o10",
        method="spring_balls",
        action="cylinder_grasp",
        semantics="native",
        force_side="on_sensor",
        compression_sign="negative_F_n",
        physical_calibration=False,
        unit="N",
        channels=len(balls),
        frames=len(t_arr),
        dt_s=dt,
        steps_executed=tick,
        expected_steps=full_steps,
        simulated_s=tick * dt,
        full_duration_s=full_steps * dt,
        run_mode="smoke" if smoke_limited else "full",
        smoke_limited=smoke_limited,
        partition_error_N=closure,
    )
    if smoke_limited or not hold.any():
        smoke_checks = dict(
            has_frames=len(t_arr) >= 1,
            finite_outputs=bool(np.isfinite(f_arr).all() and np.isfinite(q_arr).all()),
            step_vector_closure=closure < 1e-5,
            no_tension=float(f_arr[:, :, 2].max()) <= 1e-9,
        )
        meta.update(
            smoke_checks=smoke_checks,
            smoke_passed=all(smoke_checks.values()),
            full_physical_acceptance=False,
            passed=False,
        )
    else:
        rise = float(np.min(q_arr[hold, obj, 2]) - q_arr[0, obj, 2])
        drift = float(np.linalg.norm(np.ptp(q_arr[hold, obj, :3], axis=0)))
        weight_error = float(np.linalg.norm(all_arr[hold].mean(0) - [0.0, 0.0, mass * 9.81]) / (mass * 9.81))
        gates = dict(
            airborne=rise > 0.05,
            drift=drift < 0.003,
            table_clear=bool(abs(fl_arr[hold]).max() < 0.01),
            complete=last == "settle_released",
            released=bool(abs(f_arr[-20:]).max() < 0.02),
            step_vector_closure=closure < 1e-5,
            weight_balance=weight_error < 0.05,
        )
        full_ok = all(gates.values())
        meta.update(
            checks=gates,
            full_physical_acceptance=full_ok,
            passed=full_ok,
            hold_rise_m=rise,
            hold_drift_m=drift,
            hold_weight_error_relative=weight_error,
        )
    (out / "source.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
