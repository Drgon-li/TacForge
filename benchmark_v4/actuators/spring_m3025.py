"""Full closed-chain M3025 Newton grasp with bilateral 77-site V4.1 spring balls."""

from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from benchmark_v4.actuators.paths import asset_dir, require_fresh_output
from benchmark_v4.actuators.registry import spring_profile


def xyz(vals) -> str:
    return " ".join(map(str, vals))


def ramp(t: float, a: float, b: float) -> float:
    v = float(np.clip((t - a) / (b - a), 0.0, 1.0))
    return v * v * (3.0 - 2.0 * v)


def scene(springs: bool, assets_root: Path | str | None = None) -> str:
    base_dir = asset_dir("m3025", assets_root)
    src = base_dir / "mujoco" / "gripper_custom_tactile.xml"
    root = ET.parse(src).getroot()
    root.find("compiler").set("meshdir", str(src.parent / "converted_meshes"))
    root.find(".//mesh[@name='m3025_surface_hull']").set("file", "collision_convex_hull.obj")
    root.find("option").set("timestep", ".0001")
    root.find("option").set("cone", "elliptic")
    root.find("actuator/position").set("forcerange", "-.35 .35")
    base = root.find(".//body[@name='base_link']")
    base.set("pos", "0 0 .244")
    base.set("quat", "0 1 0 0")
    ET.SubElement(base, "joint", name="lift", type="slide", axis="0 0 -1")
    ET.SubElement(root.find("actuator"), "position", name="hoist", joint="lift", kp="30000", kv="260")
    w = root.find("worldbody")
    ET.SubElement(w, "geom", name="support", type="box", pos="0 0 .007", size=".085 .06 .007", contype="4", conaffinity="1")
    obj = ET.SubElement(w, "body", name="cylinder", pos="0 0 .033")
    ET.SubElement(obj, "freejoint", name="free_cylinder")
    ET.SubElement(
        obj,
        "geom",
        name="load",
        type="cylinder",
        size=".0125 .019",
        mass=".035",
        friction=".8 .005 .0001",
        contype="1",
        conaffinity="6",
        solref=".006 1",
    )
    if springs:
        cfg = json.loads((base_dir / "m3025.json").read_text(encoding="utf-8"))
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
                ball = ET.SubElement(host, "body", name=f"ball_{ch:03d}", pos=xyz(np.asarray(p) - radius * n_vec))
                ET.SubElement(
                    ball,
                    "joint",
                    name=f"spring_{ch:03d}",
                    type="slide",
                    axis=xyz(n_vec),
                    armature=str(law["armature_kg"]),
                    damping=str(law["c_ns_m"]),
                    stiffness=str(law["k_n_m"]),
                    range=xyz(law["travel_range_m"]),
                )
                ET.SubElement(
                    ball,
                    "geom",
                    name=f"taxel_{ch:03d}",
                    type="sphere",
                    size=str(radius),
                    mass=str(law["mass_kg"]),
                    solref=".0006 1",
                    solimp=xyz(v41["contact"]["solimp"]),
                    friction=".8 0 0",
                    contype="2",
                    conaffinity="1",
                )
    return ET.tostring(root, encoding="unicode")


def run(out: Path, limit: int = 0, assets_root: Path | str | None = None) -> dict | None:
    import mujoco as mj
    import newton

    out = require_fresh_output(out)
    base_dir = asset_dir("m3025", assets_root)
    dt = 0.0001
    xml_nospring = scene(False, assets_root)
    xml_spring = scene(True, assets_root)
    ref = mj.MjModel.from_xml_string(xml_nospring)
    initial = np.load(base_dir / "initial_qpos.npy")
    if ref.nq != len(initial):
        raise ValueError((ref.nq, len(initial)))

    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    newton.solvers.SolverMuJoCo.register_custom_attributes(b)
    b.add_mjcf(xml_spring, collapse_fixed_joints=False, parse_visuals=False, parse_sites=True, ctrl_direct=True)
    by_joint = {n.split("/")[-1]: j for j, n in enumerate(b.joint_label)}
    for j in range(ref.njnt):
        name = mj.mj_id2name(ref, mj.mjtObj.mjOBJ_JOINT, j)
        if name == "free_cylinder":
            continue
        if name not in by_joint:
            raise KeyError((name, list(by_joint)[:12]))
        b.joint_q[b.joint_q_start[by_joint[name]]] = initial[ref.jnt_qposadr[j]]

    model = b.finalize(device="cpu")
    solver = newton.solvers.SolverMuJoCo(
        model,
        use_mujoco_cpu=True,
        use_mujoco_contacts=True,
        integrator="implicitfast",
        cone="elliptic",
        iterations=80,
        skip_visual_only_geoms=True,
    )
    mm = solver.mj_model

    xml = ET.fromstring(xml_spring)
    source_sites = {
        s.get("name"): (body.get("name"), np.fromstring(s.get("pos", "0 0 0"), sep=" "))
        for body in xml.iter("body")
        for s in body.findall("site")
    }
    for ei, conn in enumerate(xml.find("equality").findall("connect")):
        if mm.eq_type[ei] != mj.mjtEq.mjEQ_CONNECT or mm.eq_objtype[ei] != mj.mjtObj.mjOBJ_BODY:
            continue
        for side, body_id in enumerate((mm.eq_obj1id[ei], mm.eq_obj2id[ei])):
            body_name, local = source_sites[conn.get(f"site{side + 1}")]
            actual = mj.mj_id2name(mm, mj.mjtObj.mjOBJ_BODY, int(body_id))
            expected = next(n for n in model.body_label if n.split("/")[-1] == body_name)
            if actual not in (expected, expected.replace("/", "_")):
                raise ValueError((actual, expected))
            mm.eq_data[ei, side * 3 : side * 3 + 3] = local
    if mm.neq < 5:
        raise ValueError("M3025 four loop closures and mirror coupling required: " + str(mm.neq))

    original = mj.MjModel.from_xml_string(xml_spring)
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
    obj = bodies["cylinder"]
    hosts = [bodies[k + "_m3025"] for k in ("left", "right")]
    geo = json.loads((base_dir / "m3025.json").read_text(encoding="utf-8"))
    xy = np.asarray(geo["positions_m"], dtype=np.float64)[:, :2]
    chans = {labs[f"taxel_{j:03d}"]: j for j in range(154)}
    object_id = labs["load"]
    support = labs["support"]
    rows = []
    u = ctl.mujoco.ctrl.numpy().copy()

    close_duration = 2.625
    extra_close_time = close_duration - 0.75
    full_duration = 3.75 + extra_close_time
    total = round(full_duration / dt) + 1
    end_steps = min(limit or total, total)
    for i in range(end_steps):
        physical_time = i * dt
        t = float(np.interp(physical_time, [0.0, 0.30, 1.05 + extra_close_time, 3.75 + extra_close_time], [0.0, 0.30, 1.05, 3.75]))
        close = ramp(t, 0.30, 1.05) - ramp(t, 2.95, 3.48)
        u.flat[0] = -0.4 + 0.30 * close
        u.flat[1] = 0.046 * (ramp(t, 1.22, 1.95) - ramp(t, 2.38, 2.9))
        ctl.mujoco.ctrl.assign(u)
        if i % 50 == 0:
            q = s0.body_q.numpy().copy()
        s0.clear_forces()
        solver.step(s0, s1, ctl, None, dt)
        s0, s1 = s1, s0
        if i % 50:
            continue
        bases = Rotation.from_quat(q[hosts, 3:]).as_matrix()
        vec = np.zeros((154, 3), dtype=np.float64)
        other = np.zeros(3, dtype=np.float64)
        allf = np.zeros(3, dtype=np.float64)
        floor = np.zeros(3, dtype=np.float64)
        for ic, c in enumerate(solver.mj_data.contact):
            g0, g1 = int(c.geom[0]), int(c.geom[1])
            if object_id not in (g0, g1):
                continue
            g = g0 if g1 == object_id else g1
            raw = np.zeros(6)
            mj.mj_contactForce(mm, solver.mj_data, ic, raw)
            world = c.frame.reshape(3, 3).T @ raw[:3] * (1.0 if g1 == object_id else -1.0)
            allf += world
            if g in chans:
                j = chans[g]
                vec[j] -= world @ bases[j // 77]
            else:
                other += world
            if g == support:
                floor += world
        phase = (
            "preclose" if t < 0.3 else
            "close" if t < 1.05 else
            "grip_hold" if t < 1.22 else
            "lift" if t < 1.95 else
            "lift_hold" if t < 2.38 else
            "place" if t < 2.95 else
            "release" if t < 3.48 else
            "settle_released"
        )
        rows.append((physical_time, phase, q, bases, vec, other, allf, floor))

    t_arr, ph_arr, q_arr, R_arr, f_arr, oth_arr, all_arr, flr_arr = map(np.asarray, zip(*rows))
    hold = ph_arr == "lift_hold"
    smoke_limited = bool(limit and end_steps < total)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "signals.npz",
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
        object_radius_m=0.0125,
        object_height_m=0.038,
        channel_id=np.arange(154),
        pad_index=np.arange(154) // 77,
        taxel_uv_m=np.tile(xy, (2, 1)),
        support_normal_force_N=flr_arr[:, 2],
        other_object_force_world_N=oth_arr,
        all_object_force_world_N=all_arr,
    )
    share = -np.einsum("tpi,tpji->tj", f_arr.reshape(len(t_arr), 2, 77, 3).sum(2), R_arr)
    closure = float(np.abs(share + oth_arr - all_arr).max())
    meta: dict = dict(
        asset="m3025",
        method="spring_balls",
        semantics="native",
        action="cylinder_grasp",
        unit="N",
        force_side="on_sensor",
        compression_sign="negative_F_n",
        physical_calibration=False,
        channels=154,
        frames=len(t_arr),
        close_duration_s=close_duration,
        physics_step_s=dt,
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
        lift = float(q_arr[hold, obj, 2].min() - q_arr[0, obj, 2])
        drift = float(np.linalg.norm(np.ptp(q_arr[hold, obj, :3], axis=0)))
        err = float(np.linalg.norm(share[hold].mean(0) - [0.0, 0.0, 0.035 * 9.81]) / (0.035 * 9.81))
        checks = dict(
            complete=bool(ph_arr[-1] == "settle_released"),
            airborne=lift > 0.03,
            stable=drift < 0.003,
            table_clear=bool(abs(flr_arr[hold]).max() < 0.01),
            balance=err < 0.05,
            released=bool(abs(f_arr[-20:]).max() < 0.005),
        )
        full_ok = all(checks.values())
        meta.update(
            hold_rise_m=lift,
            hold_drift_m=drift,
            hold_weight_error_relative=err,
            checks=checks,
            full_physical_acceptance=full_ok,
            passed=full_ok,
        )
    (out / "source.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
