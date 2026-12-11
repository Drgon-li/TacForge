"""LEAP + uSkin palm-held cylinder with 368 independently sliding V4.1 spring taxels."""

from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from benchmark_v4.actuators.paths import asset_dir, require_fresh_output
from benchmark_v4.actuators.registry import spring_profile
from benchmark_v4.actuators.spring_m3025 import xyz


def make_scene(springs: bool = True, assets_root: Path | str | None = None) -> str:
    base_dir = asset_dir("leap_uskin", assets_root)
    a = np.load(base_dir / "layout_motion.npz")
    root = ET.parse(base_dir / "leapXela_base_model.xml").getroot()
    root.find("compiler").set("meshdir", str(base_dir / "meshes"))
    root.find("option").set("timestep", ".0001")
    root.remove(root.find("sensor"))
    if springs:
        cfg = spring_profile()
        mech = cfg["mechanics"]
        radius = mech["radius_m"]
        mass = mech["mass_kg"]
    hosts = {b.get("name"): b for b in root.iter("body")}
    hosts["palm"].set("pos", xyz(a["palm_position"]))
    hosts["palm"].set("quat", xyz(a["palm_quat_wxyz"]))
    for patch in a["patch_names"]:
        g = root.find(f".//geom[@name='{patch}']")
        if g is not None:
            g.set("contype", "0")
            g.set("conaffinity", "0")
    for ch, (pos, R, name) in enumerate(zip(a["xyz"], a["bases"], a["hosts"])) if springs else ():
        normal = R[:, 2]
        child = ET.SubElement(hosts[str(name)], "body", name=f"ball_{ch:03d}", pos=xyz(pos - radius * normal))
        ET.SubElement(
            child,
            "joint",
            name=f"spring_{ch:03d}",
            type="slide",
            axis=xyz(normal),
            armature=str(mech["armature_kg"]),
            damping=str(mech["c_ns_m"]),
            stiffness=str(mech["k_n_m"]),
            range=xyz(mech["travel_range_m"]),
        )
        ET.SubElement(child, "inertial", pos="0 0 0", mass=str(mass), diaginertia=xyz([0.4 * mass * radius**2] * 3))
        ET.SubElement(
            child,
            "geom",
            name=f"taxel_{ch:03d}",
            type="sphere",
            size=str(radius),
            mass=str(mass),
            priority="1",
            solref=".0006 1",
            solimp=xyz(cfg["contact"]["solimp"]),
            friction=".8 0 0",
            contype="8",
            conaffinity="0",
        )
    obj = ET.SubElement(root.find("worldbody"), "body", name="held_cylinder", pos=xyz(a["center"]), quat=xyz(a["object_quat_wxyz"]))
    ET.SubElement(obj, "freejoint", name="free_load")
    ET.SubElement(obj, "geom", name="load_geom", type="cylinder", size=".015 .03375", mass=".035", friction=".8 .015 .001", condim="3", contype="3", conaffinity="11")
    return ET.tostring(root, encoding="unicode")


def run(out: Path, limit: int = 0, assets_root: Path | str | None = None) -> dict | None:
    import mujoco as mj
    import newton

    out = require_fresh_output(out)
    base_dir = asset_dir("leap_uskin", assets_root)
    a = np.load(base_dir / "layout_motion.npz")
    xml = make_scene(springs=True, assets_root=assets_root)
    ref = mj.MjModel.from_xml_string(xml)
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    newton.solvers.SolverMuJoCo.register_custom_attributes(b)
    b.add_mjcf(xml, collapse_fixed_joints=False, parse_visuals=False, parse_sites=False, ctrl_direct=True)
    by_joint = {n.split("/")[-1]: j for j, n in enumerate(b.joint_label)}
    old = ET.parse(base_dir / "leapXela_base_model.xml").getroot()
    old.find("compiler").set("meshdir", str(base_dir / "meshes"))
    original = mj.MjModel.from_xml_string(ET.tostring(old, encoding="unicode"))
    for j in range(original.njnt):
        name = mj.mj_id2name(original, mj.mjtObj.mjOBJ_JOINT, j)
        b.joint_q[b.joint_q_start[by_joint[name]]] = a["q0"][original.jnt_qposadr[j]]

    model = b.finalize(device="cpu")
    solver = newton.solvers.SolverMuJoCo(
        model,
        use_mujoco_cpu=True,
        use_mujoco_contacts=True,
        integrator="implicitfast",
        cone="elliptic",
        impratio=10.0,
        iterations=80,
        skip_visual_only_geoms=True,
    )
    s0, s1 = model.state(), model.state()
    ctl = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    if solver.newton_shape_to_mjc_geom is None:
        solver._create_inverse_shape_mapping()
    lookup = {name.split("/")[-1]: int(g) for name, g in zip(model.shape_label, solver.newton_shape_to_mjc_geom.numpy().ravel()) if g >= 0}
    mm = solver.mj_model
    for name, g in lookup.items():
        j = mj.mj_name2id(ref, mj.mjtObj.mjOBJ_GEOM, name)
        if j >= 0:
            mm.geom_contype[g] = ref.geom_contype[j]
            mm.geom_conaffinity[g] = ref.geom_conaffinity[j]
    for j in range(mm.nu):
        mm.actuator_gainprm[j] = ref.actuator_gainprm[j]
        mm.actuator_biasprm[j] = ref.actuator_biasprm[j]

    bodies = {n.split("/")[-1]: j for j, n in enumerate(model.body_label)}
    obj = bodies["held_cylinder"]
    id_host = np.array([bodies[str(n)] for n in a["hosts"]])
    channels = {lookup[f"taxel_{j:03d}"]: j for j in range(368)}
    rows = []
    u = ctl.mujoco.ctrl.numpy().copy()
    clock = a["time_s"]
    commands = a["ctrl"]
    dt = 0.0001
    full_duration = float(clock[-1] - clock[0])
    total = round(full_duration / dt) + 1
    end_steps = min(limit or total, total)
    for i in range(end_steps):
        t = i * dt
        if i % 50 == 0:
            s = min(int(np.searchsorted(clock - clock[0], t, side="right")) - 1, len(clock) - 2)
            v = float(np.clip((t + clock[0] - clock[s]) / (clock[s + 1] - clock[s]), 0.0, 1.0))
            u[:] = (1.0 - v) * commands[s] + v * commands[s + 1]
            ctl.mujoco.ctrl.assign(u)
            q = s0.body_q.numpy().copy()
        s0.clear_forces()
        solver.step(s0, s1, ctl, None, dt)
        s0, s1 = s1, s0
        if i % 50:
            continue
        R = Rotation.from_quat(q[id_host, 3:]).as_matrix() @ a["bases"]
        f = np.zeros((368, 3), dtype=np.float64)
        allf = np.zeros(3, dtype=np.float64)
        other = np.zeros(3, dtype=np.float64)
        for ic, c in enumerate(solver.mj_data.contact):
            g0, g1 = int(c.geom[0]), int(c.geom[1])
            if lookup["load_geom"] not in (g0, g1):
                continue
            g = g0 if g1 == lookup["load_geom"] else g1
            raw = np.zeros(6)
            mj.mj_contactForce(mm, solver.mj_data, ic, raw)
            world = c.frame.reshape(3, 3).T @ raw[:3] * (1.0 if g1 == lookup["load_geom"] else -1.0)
            allf += world
            if g in channels:
                ch = channels[g]
                f[ch] -= world @ R[ch]
            else:
                other += world
        rows.append((t, q, f, R, other, allf))

    t_arr, q_arr, f_arr, R_arr, oth_arr, all_arr = map(np.asarray, zip(*rows))
    hold = t_arr > full_duration - 0.5
    smoke_limited = bool(limit and end_steps < total)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "signals.npz",
        time_s=t_arr,
        phase=np.where(hold, "palm_hold", "close"),
        pose_time_s=t_arr,
        basis_world=R_arr,
        force_uvn_N=f_arr,
        valid=np.isfinite(f_arr),
        body_pose_xyzw=q_arr,
        body_names=model.body_label,
        object_pose_xyzw=q_arr[:, obj],
        object_mass_kg=0.035,
        object_radius_m=0.015,
        object_height_m=0.0675,
        channel_id=np.arange(368),
        pad_index=a["pad_index"],
        taxel_uv_m=a["taxel_uv_m"],
        other_object_force_world_N=oth_arr,
        all_object_force_world_N=all_arr,
    )
    share = -np.einsum("tci,tcji->tj", f_arr, R_arr)
    closure = float(np.abs(share + oth_arr - all_arr).max())
    meta: dict = dict(
        asset="leap_uskin",
        method="spring_balls",
        action="palm_hold",
        semantics="native",
        force_side="on_sensor",
        compression_sign="negative_F_n",
        physical_calibration=False,
        unit="N",
        channels=368,
        frames=len(t_arr),
        dt_s=dt,
        steps_executed=end_steps,
        expected_steps=total,
        simulated_s=end_steps * dt,
        full_duration_s=full_duration,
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
        drift = float(np.linalg.norm(np.ptp(q_arr[hold, obj, :3], axis=0)))
        err = float(np.linalg.norm(all_arr[hold].mean(0) - [0.0, 0.0, 0.035 * 9.81]) / (0.035 * 9.81))
        gates = dict(
            held=bool(q_arr[hold, obj, 2].min() > 0.08),
            stable=drift < 0.005,
            pads_bearing=bool(np.all(np.linalg.norm(f_arr[hold], axis=2).max(1) > 0.01)),
            weight_balance=err < 0.05,
        )
        full_ok = all(gates.values())
        meta.update(
            checks=gates,
            full_physical_acceptance=full_ok,
            passed=full_ok,
            hold_drift_m=drift,
            hold_weight_error_relative=err,
        )
    (out / "source.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
