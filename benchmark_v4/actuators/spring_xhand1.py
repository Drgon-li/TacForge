"""XHAND1 12-motor pinch with V4.1 compliant spring-ball taxels on all five fingertips."""

from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from benchmark_v4.actuators.paths import asset_dir, require_fresh_output
from benchmark_v4.actuators.registry import spring_profile
from benchmark_v4.actuators.spring_m3025 import ramp, xyz


def make_scene(springs: bool = True, assets_root: Path | str | None = None):
    base_dir = asset_dir("xhand1", assets_root)
    root = ET.parse(base_dir / "xhand_right.xml").getroot()
    root.find("compiler").set("meshdir", str(base_dir / "assets" / "right"))
    root.find("option").set("timestep", ".0001")
    keys = root.find("keyframe")
    pinch = np.fromstring(keys.find("key[@name='xhand_pinch']").get("ctrl"), sep=" ")
    root.remove(keys)
    root.remove(root.find("sensor"))
    if springs:
        cfg = spring_profile()
        mech = cfg["mechanics"]
        radius = mech["radius_m"]
        mass = mech["mass_kg"]
    hosts = []
    local_bases = []
    uv = []
    for b in list(root.iter("body")):
        sites = b.findall("site")
        if len(sites) != 120:
            continue
        hosts.append(b.get("name"))
        p = np.array([np.fromstring(s.get("pos"), sep=" ") for s in sites]).reshape(10, 12, 3)
        v, u = np.gradient(p, axis=(0, 1))
        n = np.cross(u, v)
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        if np.sum((p - p.mean((0, 1))) * n) < 0:
            n = -n
        u /= np.linalg.norm(u, axis=2, keepdims=True)
        v = np.cross(n, u)
        local_bases.extend(np.stack([u, v, n], axis=-1).reshape(120, 3, 3))
        du = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=1), axis=2).mean(0))]
        dv = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=2).mean(1))]
        uv.extend(np.stack(np.meshgrid(du - du.mean(), dv - dv.mean()), axis=-1).reshape(-1, 2))
        for child in b.findall("body"):
            if child.get("name", "").endswith("_tip"):
                for g in child.findall("geom"):
                    if g.get("class") == "xhand_collision":
                        g.set("contype", "0")
                        g.set("conaffinity", "0")
        if not springs:
            continue
        for j, (pt, normal) in enumerate(zip(p.reshape(-1, 3), n.reshape(-1, 3))):
            ch = (len(hosts) - 1) * 120 + j
            body = ET.SubElement(b, "body", name=f"ball_{ch:03d}", pos=xyz(pt - radius * normal))
            ET.SubElement(
                body,
                "joint",
                name=f"spring_{ch:03d}",
                type="slide",
                axis=xyz(normal),
                armature=str(mech["armature_kg"]),
                damping=str(mech["c_ns_m"]),
                stiffness=str(mech["k_n_m"]),
                range=xyz(mech["travel_range_m"]),
            )
            ET.SubElement(body, "inertial", pos="0 0 0", mass=str(mass), diaginertia=xyz([0.4 * mass * radius**2] * 3))
            ET.SubElement(
                body,
                "geom",
                name=f"taxel_{ch:03d}",
                type="sphere",
                size=str(radius),
                mass=str(mass),
                priority="1",
                solref=".0006 1",
                solimp=xyz(cfg["contact"]["solimp"]),
                friction=".8 0 0",
                contype="2",
                conaffinity="1",
            )
    if len(hosts) != 5:
        raise ValueError(hosts)
    w = root.find("worldbody")
    base = w.find("body")
    ET.SubElement(base, "joint", name="hoist", type="slide", axis="0 0 1", damping="5")
    ET.SubElement(root.find("actuator"), "position", name="hoist", joint="hoist", kp="40000", kv="260")
    ET.SubElement(w, "geom", name="support", type="cylinder", size=".012 .04", pos=".077 .05 .045", contype="1", conaffinity="1")
    obj = ET.SubElement(w, "body", name="load", pos=".077 .05 .104")
    ET.SubElement(obj, "freejoint", name="free_load")
    inertia = 0.035 * (3 * 0.016**2 + 0.038**2) / 12
    ET.SubElement(obj, "inertial", pos="0 0 0", mass=".035", diaginertia=xyz([inertia, inertia, 0.035 * 0.016**2 / 2]))
    ET.SubElement(obj, "geom", name="load_geom", type="cylinder", size=".016 .019", mass=".035", friction="1.1 .01 .0002", condim="4", contype="1", conaffinity="3")
    act = [e.get("joint") for e in root.find("actuator")]
    return ET.tostring(root, encoding="unicode"), pinch, act, hosts, np.asarray(local_bases), np.asarray(uv)


def run(out: Path, limit: int = 0, assets_root: Path | str | None = None) -> dict | None:
    import mujoco as mj
    import newton

    out = require_fresh_output(out)
    xml, pinch, act, hosts, local_bases, uv = make_scene(springs=True, assets_root=assets_root)
    start = 0.71 * pinch
    start[3:6] = pinch[3:6]
    start[3] = -0.174
    end = 0.97 * pinch
    end[3:6] = pinch[3:6]

    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    newton.solvers.SolverMuJoCo.register_custom_attributes(b)
    b.add_mjcf(
        xml,
        collapse_fixed_joints=False,
        parse_visuals=False,
        parse_sites=False,
        ctrl_direct=True,
        visual_classes=("xhand_visual",),
        collider_classes=("xhand_collision",),
    )
    by_joint = {n.split("/")[-1]: j for j, n in enumerate(b.joint_label)}
    for j, val in zip(act, start):
        b.joint_q[b.joint_q_start[by_joint[j]]] = val
    model = b.finalize(device="cpu")
    solver = newton.solvers.SolverMuJoCo(
        model,
        use_mujoco_cpu=True,
        use_mujoco_contacts=True,
        integrator="implicitfast",
        cone="elliptic",
        impratio=100.0,
        iterations=80,
        skip_visual_only_geoms=True,
    )
    s0, s1 = model.state(), model.state()
    ctl = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    if solver.newton_shape_to_mjc_geom is None:
        solver._create_inverse_shape_mapping()
    lookup = {name.split("/")[-1]: int(g) for name, g in zip(model.shape_label, solver.newton_shape_to_mjc_geom.numpy().ravel()) if g >= 0}
    bodies = {n.split("/")[-1]: j for j, n in enumerate(model.body_label)}
    obj = bodies["load"]
    host_ids = [bodies[k] for k in hosts]
    channels = {lookup[f"taxel_{j:03d}"]: j for j in range(600)}
    mm = solver.mj_model
    dt = 0.0001
    full_steps = 45001
    end_steps = min(limit or full_steps, full_steps)
    rows = []
    u = ctl.mujoco.ctrl.numpy().copy()
    win_count = 0
    win_start_idx = 0

    def _xhand_phase(t_mid: float) -> str:
        return (
            "preclose" if t_mid < 0.2 else
            "close" if t_mid < 1.65 else
            "grip_hold" if t_mid < 1.87 else
            "lift" if t_mid < 2.57 else
            "lift_hold" if t_mid < 3.05 else
            "place" if t_mid < 3.65 else
            "release" if t_mid < 4.22 else
            "settle_released"
        )

    for i in range(end_steps):
        t = i * dt
        close = ramp(t, 0.20, 1.65) - ramp(t, 3.65, 4.22)
        u.flat[:-1] = start + (end - start) * close
        u.flat[-1] = 0.042 * (ramp(t, 1.87, 2.57) - ramp(t, 3.05, 3.62))
        ctl.mujoco.ctrl.assign(u)
        offset = i % 50
        if offset == 0:
            win_start_idx = i
            win_target = min(50, end_steps - i)
            world_sum = np.zeros((len(channels), 3), dtype=np.float64)
            all_sum = np.zeros(3, dtype=np.float64)
            other_sum = np.zeros(3, dtype=np.float64)
            floor_sum = np.zeros(3, dtype=np.float64)
            win_count = 0
            q = s0.body_q.numpy().copy()
        if offset == win_target // 2:
            q = s0.body_q.numpy().copy()
        s0.clear_forces()
        solver.step(s0, s1, ctl, None, dt)
        s0, s1 = s1, s0
        for ic, c in enumerate(solver.mj_data.contact):
            g0, g1 = int(c.geom[0]), int(c.geom[1])
            if lookup["load_geom"] not in (g0, g1):
                continue
            g = g0 if g1 == lookup["load_geom"] else g1
            raw = np.zeros(6)
            mj.mj_contactForce(mm, solver.mj_data, ic, raw)
            world = c.frame.reshape(3, 3).T @ raw[:3] * (1.0 if g1 == lookup["load_geom"] else -1.0)
            all_sum += world
            if g in channels:
                world_sum[channels[g]] -= world
            else:
                other_sum += world
            if g == lookup["support"]:
                floor_sum += world
        win_count += 1
        if offset == 49 or (i == end_steps - 1 and (not rows or (limit and end_steps < full_steps))):
            t_start = win_start_idx * dt
            t_end = (i + 1) * dt
            t_mid = (i - (win_count - 1) / 2.0) * dt if win_count < 50 else (i - 24) * dt
            hR = Rotation.from_quat(q[host_ids, 3:]).as_matrix()
            R = np.repeat(hR, 120, axis=0) @ local_bases
            f = np.einsum("ci,cij->cj", world_sum / float(win_count), R)
            allf, other, floor = all_sum / float(win_count), other_sum / float(win_count), floor_sum / float(win_count)
            rows.append((t_mid, t_start, t_end, win_count, _xhand_phase(t_mid), q, f, hR, other, allf, floor))
            win_count = 0

    t_arr, ts_arr, te_arr, nsub_arr, ph_arr, q_arr, f_arr, hR_arr, oth_arr, all_arr, flr_arr = map(np.asarray, zip(*rows))
    hold = ph_arr == "lift_hold"
    smoke_limited = bool(limit and end_steps < full_steps)
    out.mkdir(parents=True, exist_ok=True)
    R_arr = np.repeat(hR_arr, 120, axis=1) @ local_bases
    np.savez_compressed(
        out / "signals.npz",
        time_s=t_arr,
        force_window_start_s=ts_arr,
        force_window_end_s=te_arr,
        force_window_substeps=nsub_arr.astype(np.int16),
        phase=ph_arr,
        pose_time_s=t_arr,
        basis_world=R_arr,
        force_uvn_N=f_arr,
        valid=np.isfinite(f_arr),
        body_pose_xyzw=q_arr,
        body_names=model.body_label,
        object_pose_xyzw=q_arr[:, obj],
        object_mass_kg=0.035,
        object_radius_m=0.016,
        object_height_m=0.038,
        channel_id=np.arange(600),
        pad_index=np.arange(600) // 120,
        taxel_uv_m=uv,
        other_object_force_world_N=oth_arr,
        all_object_force_world_N=all_arr,
        support_normal_force_N=flr_arr[:, 2],
    )
    share = -np.einsum("tci,tcji->tj", f_arr, R_arr)
    closure = float(abs(share + oth_arr - all_arr).max())
    meta: dict = dict(
        asset="xhand1",
        method="spring_balls",
        action="cylinder_grasp",
        semantics="native",
        force_side="on_sensor",
        compression_sign="negative_F_n",
        physical_calibration=False,
        unit="N",
        channels=600,
        frames=len(t_arr),
        readout_Hz=200.0,
        dt_s=dt,
        steps_executed=end_steps,
        expected_steps=full_steps,
        simulated_s=end_steps * dt,
        full_duration_s=(full_steps - 1) * dt,
        run_mode="smoke" if smoke_limited else "full",
        smoke_limited=smoke_limited,
        force_window_s=0.005,
        force_window_timestamp="midpoint",
        force_window_substeps=int(nsub_arr[-1]) if len(nsub_arr) == 1 else 50,
        readout_mode="per-taxel world impulse / window duration",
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
        err = float(np.linalg.norm(all_arr[hold].mean(0) - [0.0, 0.0, 0.035 * 9.81]) / (0.035 * 9.81))
        gates = dict(
            airborne=rise > 0.02,
            stable=drift < 0.003,
            table_clear=bool(abs(flr_arr[hold]).max() < 0.01),
            released=bool(abs(f_arr[-20:]).max() < 0.02),
            step_vector_closure=closure < 1e-5,
            weight_balance=err < 0.05,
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
