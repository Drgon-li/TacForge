"""OP3 bilateral gripper adapter for spring_balls, hydroelastic, and online_sdf.

Loads the user-supplied local OP3 gripper package under benchmark_v4/assets/actuators/op3/
without bundling proprietary vendor meshes or external network links.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import uuid

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from benchmark_v4.actuators.paths import asset_dir, require_fresh_output
from benchmark_v4.actuators.registry import hydro_tip_profile, spring_profile
from benchmark_v4.actuators.runtime import FaceMap


def _load_op3_backend(assets_root: Path | str | None = None):
    op3_dir = asset_dir("op3", assets_root)
    src_dir = (op3_dir / "src").resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(
            f"Missing local OP3 gripper source directory under {op3_dir}; "
            "run `python -m benchmark_v4.actuators doctor` to inspect required local files."
        )
    existing = sys.modules.get("isaac_tacforge")
    if existing is not None:
        existing_paths = [Path(p).resolve() for p in getattr(existing, "__path__", [])]
        if not any(src_dir in (p, *p.parents) for p in existing_paths):
            raise RuntimeError(
                "Top-level package 'isaac_tacforge' is already loaded from another root; "
                "run OP3 in a fresh Python process."
            )
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    asset80 = importlib.import_module("isaac_tacforge.asset80")
    config = importlib.import_module("isaac_tacforge.config")
    grasp = importlib.import_module("isaac_tacforge.backends.grasp")
    record = importlib.import_module("isaac_tacforge.record")
    return asset80, config, grasp, record


def _make_user_output_recorder(record_mod):
    """Build a Recorder subclass allowing any user-chosen output dir with read-only OP3 assets."""

    base_cls = record_mod.Recorder

    class _UserOutputRecorder(base_cls):
        def __init__(self, output_root, plan, backend):
            output_root = Path(output_root).resolve()
            self.id = uuid.uuid4().hex
            self.final = output_root / self.id
            self.path = output_root / (".partial-" + self.id)
            self.path.mkdir(parents=True, exist_ok=False)
            self.source = record_mod.source_inventory()
            versions = {}
            for name in ("numpy", "newton", "warp-lang", "isaacsim", "mujoco", "mujoco-warp"):
                try:
                    versions[name] = importlib.metadata.version(name)
                except importlib.metadata.PackageNotFoundError:
                    versions[name] = None
            self.meta = {
                "schema_version": "isaac-tacforge-native-1",
                "recording_state_snapshot_policy": "independent-copy-v2",
                "run_uuid": self.id,
                "plan": plan,
                "backend": backend,
                "source_sha256": self.source,
                "environment": {
                    "hostname": platform.node(),
                    "python": sys.version,
                    "platform": platform.platform(),
                    "packages": versions,
                },
                "physics_acceptance": "PENDING_REVIEW",
                "formal_collection": False,
                "training_started": False,
            }
            record_mod.json_write(self.path / "run.json", self.meta)

    return _UserOutputRecorder


def export_native_run(
    raw_run: Path,
    out: Path,
    smoke_limited: bool = False,
    dt_s: float | None = None,
) -> dict:
    """Export synchronized bilateral signed 160-channel OP3 force from native Newton contacts at 200 Hz."""
    raw_run = Path(raw_run)
    sc = json.loads((raw_run / "scene.json").read_text(encoding="utf-8"))
    checks = json.loads((raw_run / "result.json").read_text(encoding="utf-8"))
    with np.load(raw_run / "native.npz") as a:
        t = a["time_s"]
        idx = np.searchsorted(t, np.arange(round(float(t[-1]) / 0.005) + 1) * 0.005 - 1e-8)
        idx = idx[idx < len(t)]
        if len(idx) == 0:
            idx = np.array([len(t) - 1], dtype=int)
        tf = a["world_from_sensor"][idx]
        q = a["body_q"][idx]
        phase = a["phase"][idx]
        basis = tf[:, :, :3, :3]
        xy = a["layout_uv_m"]
        src = a["contact_force_on_sensor_world_N"]
        pos = a["contact_position_world_m"]
        tau = a["contact_torque_on_sensor_world_Nm"]
        ids = a["contact_element"].astype(int)
        offsets = a["contact_offsets"]
        support_normal = a["support_normal_force_N"][idx]
        hydro = "hydro_face_offsets" in a
        if hydro:
            face_times = a["hydro_time_s"]
            tris = a["hydro_triangle_world_m"]
            fo = a["hydro_face_offsets"]
            frame = a["contact_frame"]

    obj = next(s for s in sc["shapes"] if s["role"] == "indenter")
    pose = q[:, sc["indenter_body"]].copy()
    rot = Rotation.from_quat(pose[:, 3:])
    pose[:, :3] += rot.apply(obj["position"])
    pose[:, 3:] = (rot * Rotation.from_quat(obj["quat_xyzw"])).as_quat()
    method = "hydroelastic" if hydro else "spring_balls"
    n_pad = len(xy)
    vectors = np.zeros((len(idx), n_pad * 2, 3), dtype=np.float64)
    moment = np.zeros((len(idx), 2, 3), dtype=np.float64)
    outside = np.zeros_like(moment)
    native = np.zeros_like(moment)
    mapper = FaceMap(xy) if hydro else None

    for i, k in enumerate(idx):
        sl = slice(int(offsets[k]), int(offsets[k + 1]))
        if sl.start == sl.stop:
            continue
        if hydro:
            row = int(np.abs(face_times - t[k]).argmin())
            if abs(float(face_times[row] - t[k])) > 1e-7:
                raise ValueError("OP3 hydro face clock mismatch")
            tri = tris[int(fo[row]) : int(fo[row + 1])]
        for pad in range(2):
            sel = np.flatnonzero(ids[sl] // (1 if hydro else n_pad) == pad) + sl.start
            if hydro:
                sel = sel[np.linalg.norm(src[sel], axis=1) > 0.0]
            if len(sel) == 0:
                continue
            R = basis[i, pad]
            uvn = src[sel] @ R
            native[i, pad] = uvn.sum(0)
            moment[i, pad] = (np.cross(pos[sel] - tf[i, pad, :3, 3], src[sel]) + tau[sel]).sum(0) @ R
            if hydro:
                distance, j = cKDTree(tri.mean(1)).query(pos[sel])
                if float(np.max(distance)) > 1e-5 or len(set(np.atleast_1d(j).tolist())) != len(sel):
                    raise ValueError("OP3 unmatched native hydro triangle")
                front = np.abs(frame[sel, 0] @ R[:, 2]) > 0.15
                front &= (src[sel] * R[:, 2]).sum(1) < 0.0
                if front.any():
                    local = (tri[np.atleast_1d(j)[front]] - tf[i, pad, :3, 3]) @ R
                    assert mapper is not None
                    mapper.assign(local, uvn[front], vectors[i, pad * n_pad : (pad + 1) * n_pad])
                outside[i, pad] = uvn[~front].sum(0)
            else:
                np.add.at(vectors[i], ids[sel], uvn)

    data = dict(
        time_s=t[idx],
        pose_time_s=t[idx],
        force_uvn_N=vectors,
        valid=np.ones(vectors.shape, dtype=bool),
        phase=phase,
        pad_index=np.arange(n_pad * 2) // n_pad,
        channel_id=np.arange(n_pad * 2),
        taxel_uv_m=np.tile(xy, (2, 1)),
        world_from_sensor=tf,
        basis_world=basis,
        body_pose_xyzw=q,
        body_names=sc["body_labels"],
        object_pose_xyzw=pose,
        object_radius_m=obj["radius"],
        object_height_m=obj["half_height"] * 2.0,
        object_mass_kg=sc["object_mass_kg"],
        pad_source_force_uvn_N=native,
        pad_source_moment_uvn_Nm=moment,
        outside_force_uvn_N=outside,
        support_normal_force_N=support_normal,
    )
    if not hydro:
        balls = sorted(
            (s for s in sc["shapes"] if s["role"] == "sensor" and s["type"] == "sphere"),
            key=lambda s: s["element"],
        )
        if balls:
            data.update(ball_center_world_m=q[:, [b["body"] for b in balls], :3], ball_radius_m=balls[0]["radius"])

    closure = float(np.abs(vectors.reshape(len(idx), 2, n_pad, 3).sum(2) + outside - native).max())
    total = -np.einsum("tpi,tpji->tj", native, basis)
    hold = phase == "lift_hold"
    mg = 9.81 * float(sc["object_mass_kg"])
    hold_err = float(np.linalg.norm(total[hold].mean(0) - [0.0, 0.0, mg]) / mg) if hold.any() else None

    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "signals.npz", **data)
    steps_executed = checks.get("steps")
    expected_steps = checks.get("expected_steps")
    if steps_executed is not None and expected_steps is not None:
        is_smoke = int(steps_executed) < int(expected_steps)
    else:
        is_smoke = bool(smoke_limited)
    if dt_s is None:
        run_json = raw_run / "run.json"
        if run_json.is_file():
            try:
                run_meta = json.loads(run_json.read_text(encoding="utf-8"))
                dt_val = run_meta.get("plan", {}).get("sensor", {}).get("solver", {}).get("dt_s")
                if dt_val is not None:
                    dt_s = float(dt_val)
            except (OSError, ValueError, TypeError):
                dt_s = None
    if dt_s is None and steps_executed is not None and int(steps_executed) > 1 and len(t) and float(t[-1]) > 0.0:
        dt_s = float(t[-1]) / float(int(steps_executed) - 1)
    if dt_s is not None and steps_executed is not None:
        simulated_s = float(int(steps_executed) * dt_s)
    else:
        simulated_s = float(t[-1]) if len(t) else 0.0
    full_duration_s = (
        float(int(expected_steps) * dt_s)
        if dt_s is not None and expected_steps is not None
        else None
    )
    full_ok = bool(
        checks.get("engineering_checks_passed", False)
        and closure < 1e-5
        and (hold_err is not None and hold_err < 0.05)
    )
    report: dict = dict(
        asset="op3",
        method=method,
        action="cylinder_grasp",
        semantics="native",
        readout_mode="200 Hz periodic native contact force snapshot (every 5 ms)",
        force_side="on_sensor",
        compression_sign="negative_F_n",
        unit="N",
        channels=n_pad * 2,
        frames=len(idx),
        dt_s=dt_s,
        steps_executed=steps_executed,
        expected_steps=expected_steps,
        simulated_s=simulated_s,
        full_duration_s=full_duration_s,
        run_mode="smoke" if is_smoke else "full",
        smoke_limited=is_smoke,
        raw_run=str(raw_run.relative_to(out)) if raw_run.is_relative_to(out) else raw_run.name,
        simulator="Newton SolverMuJoCo",
        checks=checks.get("checks", {}),
        partition_error_N=closure,
        hold_weight_error_relative=hold_err,
        lift_m=checks.get("lift_m"),
        hold_drift_m=checks.get("hold_drift_m"),
        physical_calibration=False,
    )
    if is_smoke:
        smoke_checks = dict(
            has_frames=len(idx) >= 1,
            finite_outputs=bool(np.isfinite(vectors).all()),
            partition_closure=closure < 1e-5,
        )
        report.update(
            smoke_checks=smoke_checks,
            smoke_passed=all(smoke_checks.values()),
            full_physical_acceptance=False,
            passed=False,
        )
    else:
        report.update(full_physical_acceptance=full_ok, passed=full_ok)
    (out / "source.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_native(method: str, out: Path, steps: int = 0, assets_root: Path | str | None = None) -> dict:
    """Run OP3 spring_balls (CPU) or hydroelastic (GPU) cylinder grasp and export 160-channel signals."""
    if method not in ("spring_balls", "hydroelastic"):
        raise ValueError(f"Expected spring_balls or hydroelastic, got {method}")
    out = require_fresh_output(out)
    asset80, config, grasp, record_mod = _load_op3_backend(assets_root)
    sc = asset80.plan(method, "grasp", "cylinder")
    cfg = sc["sensor"]
    if method == "spring_balls":
        ref = spring_profile()
        mechanics = cfg["mechanics"]
        for key in ("k_n_m", "spring_target_m", "travel_range_m"):
            mechanics[key] = ref["mechanics"][key]
        mechanics["c_ns_m"] = 2 * 0.85 * np.sqrt((mechanics["mass_kg"] + mechanics["armature_kg"]) * mechanics["k_n_m"])
        cfg["contact"].update({k: ref["contact"][k] for k in ("ke_n_m", "kd_ns_m", "solimp")})
        cfg["solver"]["tolerance"] = 1e-10
    else:
        h = cfg["hydroelastic"]
        h["effective_pressure_viscosity_n_s_m3"] = 0.0008 * 0.5 * h["kh_n_m3"]
        _ = hydro_tip_profile()
    cfg.pop("sensor_config_hash", None)
    cfg["sensor_config_hash"] = config.digest(cfg)
    raw_dir = out / "raw"
    user_recorder = _make_user_output_recorder(record_mod)
    orig_grasp_rec = getattr(grasp, "Recorder", None)
    orig_mod_rec = record_mod.Recorder
    grasp.Recorder = user_recorder
    record_mod.Recorder = user_recorder
    try:
        raw_run = grasp.run(sc, raw_dir, device="cpu" if method == "spring_balls" else "cuda:0", steps=steps)
    finally:
        if orig_grasp_rec is not None:
            grasp.Recorder = orig_grasp_rec
        record_mod.Recorder = orig_mod_rec
    raw_dt = cfg.get("solver", {}).get("dt_s")
    return export_native_run(
        Path(raw_run),
        out,
        smoke_limited=steps > 0,
        dt_s=float(raw_dt) if raw_dt is not None else None,
    )


def build_online_fixture(assets_root: Path | str | None = None):
    """Build the plain-rigid CPU OP3 fixture for online CAD-SDF readout."""
    from types import SimpleNamespace
    from scipy.spatial.transform import Rotation
    from benchmark_v4.actuators.runtime import Region
    from benchmark_v4.actuators.spring_m3025 import ramp
    from benchmark_v4.actuators.online_fixtures import geometry_ids, prepare_surface

    asset80, config, grasp, _ = _load_op3_backend(assets_root)
    pp = asset80.plan("sdf", "grasp", "cylinder")
    cfg = pp["sensor"]
    cfg["asset_method"] = "rigid_online_sdf"
    cfg["rigid_cylinder_segments"] = 128
    m, solver, _, _, s0, s1, ctl, info = grasp.build(pp, "cpu")
    mm = solver.mj_model
    w = SimpleNamespace(model=m, solver=solver, s0=s0, s1=s1, ctl=ctl, obj=info["object_body"])
    labs = geometry_ids(w)
    gm = solver.newton_shape_to_mjc_geom.numpy().ravel()
    w.pads = [int(gm[s]) for s in info["shape_ids"]]
    w.load = next(g for n, g in labs.items() if "target_0" in n)
    w.floors = {g for n, g in labs.items() if "pedestal" in n or "ground" in n}
    mm.geom_solref[w.pads + [w.load]] = [0.004, 1.0]
    mm.geom_solimp[w.pads + [w.load]] = [0.95, 0.99, 0.0003, 0.5, 2.0]
    mm.opt.impratio = 100.0
    mm.opt.noslip_iterations = 4
    mm.geom_condim[w.pads + [w.load]] = 4
    part = next(x for x in info["shapes"] if x.get("role") == "indenter")
    w.radius, w.half = part["radius"], part["half_height"]
    w.cylinder_body_frame = True
    w.geom_rotation = Rotation.from_quat(part["quat_xyzw"]).as_matrix()
    w.dt = 0.0001
    w.mass = info["object_mass_kg"]
    w.regions = []
    w.host_bodies = []
    size = np.asarray(cfg["layout"]["size_uvn_m"], dtype=np.float64)
    uv = np.asarray(cfg["layout"]["uv_m"], dtype=np.float64)
    for k, (host, origin, basis) in enumerate(info["localframes"]):
        sites = np.c_[uv, np.zeros(len(uv))] @ basis.T + origin
        verts = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float64) * (size / 2)
        verts = verts @ basis.T + origin
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        p = Region(str(host), sites, np.tile(basis, (len(uv), 1, 1)), uv, verts, faces, np.arange(len(uv)) + k * len(uv))
        prepare_surface(p, verts[faces])
        p.origin = origin
        w.regions.append(p)
        w.host_bodies.append(host)

    phases = [(n, 0.35 if n == "approach" else 2.5 if n == "close" else d) for n, d in config.GRASP_PHASES]
    names = [a for a, _ in phases]
    ends = np.cumsum([b for _, b in phases])
    w.duration = float(ends[-1])
    w.phase = lambda t: names[min(int(np.searchsorted(ends, t, side="right")), len(names) - 1)]
    gap = info["opening"]
    lower_gap = gap
    z0 = info["initial_lift"]
    base = grasp.vendor()
    u = ctl.joint_target_pos.numpy().copy()

    def control(t, force):
        nonlocal gap, lower_gap
        i = min(int(np.searchsorted(ends, t, side="right")), len(names) - 1)
        s = ramp(t, 0.0 if i == 0 else ends[i - 1], ends[i])
        phase = names[i]
        z = z0
        if phase == "approach":
            gap = info["opening"] + (0.0123 - info["opening"]) * s
        elif phase in ("close", "grip_hold"):
            gap += float(np.clip(0.001 * (force.mean() - 1.0), -0.001, 0.001)) * 0.005
            lower_gap = gap
        elif phase == "lift":
            z += 0.01 * s
        elif phase == "lift_hold":
            z += 0.01
        elif phase == "lower":
            z += 0.01 * (1.0 - s)
        elif phase == "release":
            gap = lower_gap + (info["opening"] - lower_gap) * s
        elif phase in ("end", "retreat"):
            z += 0.02 * (s if phase == "retreat" else 1.0)
        stroke = float(np.interp(gap, info["gap_lookup"], info["stroke_lookup"]))
        u[info["robot_target_indices"]] = base.targets(stroke, z)
        ctl.joint_target_pos.assign(u)

    w.control = control
    return w
