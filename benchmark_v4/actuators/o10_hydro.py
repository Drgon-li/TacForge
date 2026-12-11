"""O10 articulated hand hydroelastic grasp with 5 ms world-frame impulse readout."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from benchmark_v4.actuators.o10_surface import (
    O10Pad,
    load_o10_config,
    load_o10_joint_limits,
    mallet_parts,
    vertical_extent,
)
from benchmark_v4.actuators.paths import asset_dir, require_fresh_output
from benchmark_v4.actuators.runtime import FaceMap, contact_array, install_hydro_runtime

DT = 0.0005
WINDOW = round(0.005 / DT)
FACE_WINDOW = round(0.025 / DT)
VOXEL = 0.0006
CAPACITY = 1536


class HydroHand:
    def __init__(self, o10_dir: Path, scene: Path, config: dict, hand_contract: dict):
        import newton
        from newton.geometry import HydroelasticSDF
        from pxr import Usd, UsdPhysics
        import warp as wp

        self.config = config
        self.contract = hand_contract
        self.pads = [O10Pad(s) for s in self.contract["surfaces"]]
        self.trees = [cKDTree(p.samples) for p in self.pads]
        stage = Usd.Stage.Open(str(scene))
        for path in [p.GetPath() for p in stage.Traverse() if p.GetName().startswith(("Taxel_", "spring_"))]:
            stage.RemovePrim(path)
        stage.RemovePrim("/World/Object/shape")
        if config["object"]["shape"] == "mallet":
            stage.RemovePrim("/World/Object/head")
        wrist = UsdPhysics.Joint(stage.GetPrimAtPath("/World/WristSlide"))
        wrist.GetExcludeFromArticulationAttr().Set(False)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.add_usd(stage, load_visual_shapes=False)
        bodies = {name.split("/")[-1]: i for i, name in enumerate(builder.body_label)}
        body_ids = {label: i for i, label in enumerate(builder.body_label)}
        self.authored_filter_pairs = set()
        for path, body in body_ids.items():
            rel = stage.GetPrimAtPath(path).GetRelationship("physics:filteredPairs")
            for other in rel.GetTargets() if rel else ():
                partner = body_ids.get(str(other))
                if partner is None:
                    continue
                for a in builder.body_shapes[body]:
                    for b in builder.body_shapes[partner]:
                        builder.add_shape_collision_filter_pair(a, b)
                        self.authored_filter_pairs.add(tuple(sorted((a, b))))
        self.links = [bodies[p.parent] for p in self.pads]
        self.obj = bodies["Object"]
        self.palm = bodies["palm"]
        labels = [s.split("/")[-1] for s in builder.joint_label]
        self.joints = {s: i for i, s in enumerate(labels)}
        self.joint_names = list(load_o10_joint_limits(o10_dir))
        for name, angle in self.targets(config["initial_active"]).items():
            j = self.joints[name]
            builder.joint_q[builder.joint_q_start[j]] = angle
        common = dict(mu=1.0, density=0.0, gap=0.0, margin=0.0, kh=1e10, is_hydroelastic=True, has_particle_collision=False)
        for surface, body in zip(self.contract["surfaces"], self.links, strict=True):
            masses = np.array([b["mass"] for b in surface["balls"]])
            xyz = np.array([b["position"] for b in surface["balls"]])
            radii = np.array([b["radius"] for b in surface["balls"]])
            original = builder.body_mass[body]
            old_com = np.array(builder.body_com[body])
            total = original + masses.sum()
            com = (old_com * original + masses @ xyz) / total
            inertia = np.asarray(builder.body_inertia[body]).reshape(3, 3).copy()
            for mass, offset in zip([original, *masses], [old_com - com, *(xyz - com)], strict=True):
                inertia += mass * ((offset @ offset) * np.eye(3) - np.outer(offset, offset))
            inertia += 0.4 * np.sum(masses * radii**2) * np.eye(3)
            builder.body_mass[body] = float(total)
            builder.body_com[body] = wp.vec3(*com)
            builder.body_inertia[body] = wp.mat33(*inertia.ravel())
        pad_shapes = []
        for i, (pad, body) in enumerate(zip(self.pads, self.links, strict=True)):
            mesh = newton.Mesh(pad.mesh_vertices.astype(np.float32), pad.mesh_faces.ravel(), compute_inertia=False)
            mesh.build_sdf(target_voxel_size=VOXEL, narrow_band_range=(-0.002, 0.002))
            sid = builder.add_shape_mesh(body, mesh=mesh, cfg=builder.ShapeConfig(**common), label=f"O10_pad_{i}")
            for other in range(sid):
                builder.add_shape_collision_filter_pair(other, sid)
            pad_shapes.append(sid)
        obj = config["object"]
        obj_cfg = builder.ShapeConfig(**common, sdf_target_voxel_size=VOXEL, sdf_narrow_band_range=(-0.002, 0.002))
        head_target = None
        if obj["shape"] == "box":
            x, y, z = np.asarray(obj["size"]) / 2
            target = builder.add_shape_box(self.obj, hx=x, hy=y, hz=z, cfg=obj_cfg, label="O10_target")
        elif obj["shape"] == "mallet":
            shaft_z, head_z, _ = mallet_parts(obj)
            shift = lambda z_off: wp.transform((0, 0, z_off), wp.quat_identity())
            target = builder.add_shape_cylinder(self.obj, radius=obj["radius"], half_height=obj["shaft_height"] / 2, xform=shift(shaft_z), cfg=obj_cfg, label="O10_shaft")
            x, y, z = np.asarray(obj["head_size"]) / 2
            head_target = builder.add_shape_box(self.obj, hx=x, hy=y, hz=z, xform=shift(head_z), cfg=obj_cfg, label="O10_head")
        else:
            target = builder.add_shape_cylinder(self.obj, radius=obj["radius"], half_height=obj["height"] / 2, cfg=obj_cfg, label="O10_target")

        floor = builder.shape_label.index("/World/Floor")
        builder.add_shape_collision_filter_pair(target, floor)
        if head_target is not None:
            builder.add_shape_collision_filter_pair(head_target, floor)
        r = 0.0005
        if obj["shape"] == "box":
            hx, hy, hz = np.asarray(obj["size"]) / 2 - r
            rim = [(x * hx, y * hy) for x in (-1, 1) for y in (-1, 1)]
        else:
            hz = (obj["shaft_height"] if obj["shape"] == "mallet" else obj["height"]) / 2 - r
            th = np.arange(24) * 2 * np.pi / 24
            rim = np.c_[np.cos(th), np.sin(th)] * (obj["radius"] - r)
        levels = [(-hz, rim), (hz, rim)]
        if obj["shape"] == "mallet":
            hx, hy, hz_head = np.asarray(obj["head_size"]) / 2 - r
            corners = [(x * hx, y * hy) for x in (-1, 1) for y in (-1, 1)]
            levels = [(head_z - hz_head, corners), (shaft_z + hz, rim)]
        supports = []
        for z_off, points in levels:
            for x, y in points:
                sid = builder.add_shape_sphere(
                    self.obj,
                    xform=wp.transform((x, y, z_off), wp.quat_identity()),
                    radius=r,
                    cfg=builder.ShapeConfig(density=0.0, gap=0.0, margin=0.0, mu=1.0),
                    label=f"floor_support_{len(supports)}",
                )
                for other in range(sid):
                    if other != floor:
                        builder.add_shape_collision_filter_pair(other, sid)
                supports.append(sid)

        self.model = builder.finalize(device="cuda:0")
        self.state, self.next = self.model.state(), self.model.state()
        self.control = self.model.control()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state)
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
        self.pipe = newton.CollisionPipeline(self.model, rigid_contact_max=CAPACITY, reduce_contacts=False, sdf_hydroelastic_config=hydro)
        self.contacts = self.pipe.contacts()
        self.solver = newton.solvers.SolverMuJoCo(
            self.model,
            use_mujoco_cpu=False,
            use_mujoco_contacts=False,
            solver="newton",
            integrator="implicitfast",
            cone="elliptic",
            impratio=10.0,
            iterations=100,
            tolerance=1e-8,
            ls_tolerance=0.01,
            nconmax=CAPACITY,
            njmax=4 * CAPACITY,
            skip_visual_only_geoms=False,
        )
        install_hydro_runtime(self.solver, self.contacts, self.pipe, 0.0002, dt_s=DT, tangent_law="implicit_velocity")
        if self.solver.newton_shape_to_mjc_geom is None:
            self.solver._create_inverse_shape_mapping()
        mapping = self.solver.newton_shape_to_mjc_geom.numpy().ravel()
        self.pad_by_geom = {int(mapping[sid]): i for i, sid in enumerate(pad_shapes)}
        self.target_geom = int(mapping[target])
        self.target_geoms = [self.target_geom] if head_target is None else [self.target_geom, int(mapping[head_target])]
        self.floor_geom = int(mapping[floor])
        self.object_geoms = {self.target_geom, *(int(mapping[i]) for i in supports)}
        if head_target is not None:
            self.object_geoms.add(int(mapping[head_target]))
        self.region_by_geom = np.full(self.solver.mj_model.ngeom, -1)
        for geom, region in self.pad_by_geom.items():
            self.region_by_geom[geom] = region
        self.is_object = np.zeros(self.solver.mj_model.ngeom, dtype=bool)
        self.is_object[list(self.object_geoms)] = True
        self.pad_for_shape = np.full(len(mapping), -1)
        self.pad_for_shape[pad_shapes] = np.arange(len(pad_shapes))
        self.positions = self.control.joint_target_pos.numpy().copy()
        self.dofs = np.array(builder.joint_qd_start)
        self.command(config["initial_active"], 0.0)
        self.steps = 0
        self.max_faces = 0
        if self.solver.mj_model.nv != 23:
            raise ValueError(f"Expected 16 hand hinges, a wrist slide, and a free object; nv={self.solver.mj_model.nv}")

    def targets(self, active: dict) -> dict:
        c = self.contract["controls"]
        out = {joint: active[key] for key, joint in c["ACTIVE_JOINT"].items()}
        out.update({joint: active[key] * ratio for joint, (key, ratio) in c["COUPLED"].items()})
        return out

    def command(self, active: dict, wrist: float) -> None:
        for name, angle in self.targets(active).items():
            self.positions[self.dofs[self.joints[name]]] = angle
        self.positions[self.dofs[self.joints["WristSlide"]]] = wrist
        self.control.joint_target_pos.assign(self.positions)

    def step(self) -> np.ndarray:
        self.state.clear_forces()
        self.pipe.collide(self.state, self.contacts)
        hs = self.pipe.hydroelastic_sdf
        if any(int(n.numpy()[0]) > a.shape[0] for n, a in zip(hs.iso_buffer_counts, hs.iso_buffer_coords)):
            raise RuntimeError("Hydro voxel buffer overflow")
        if int(self.contacts.rigid_contact_count.numpy()[0]) > CAPACITY:
            raise RuntimeError("Hydro contact buffer overflow")
        self.solver.step(self.state, self.next, self.control, self.contacts, DT)
        links = self.state.body_q.numpy()[self.links]
        surface = hs.get_contact_surface()
        nf = int(surface.face_contact_count.numpy()[0])
        if nf > surface.max_num_face_contacts:
            raise RuntimeError("Hydro surface buffer overflow")
        self.max_faces = max(self.max_faces, nf)
        self.sample_pose = self.state.body_q.numpy().copy()
        self.sample_vectors = np.zeros((167, 3))
        self.sample_outside = np.zeros((6, 3))
        self.sample_native = np.zeros((6, 3))
        if not hasattr(self, "mappers"):
            self.mappers = []
            for pad, source in zip(self.pads, self.contract["surfaces"]):
                poles = np.array([np.asarray(b["position"]) + b["radius"] * np.asarray(b["normal"]) for b in source["balls"]])
                self.mappers.append(FaceMap(((poles - pad.origin) @ pad.basis)[:, :2]))
        loads = np.zeros(167)
        self.face_record = None
        native = contact_array(self.solver)
        geoms = native[:, :2].astype(np.int32)
        object_side = self.is_object[geoms]
        selected = object_side.any(axis=1)
        self.target_wrench = np.zeros((3, 3))
        self.nonpad_object_world = np.zeros(3)
        if selected.any():
            rows = native[selected]
            frame = rows[:, 6:15].reshape(-1, 3, 3)
            sign = np.where(object_side[selected, 1], 1.0, -1.0)[:, None]
            normal = frame[:, 0] * rows[:, 15:16].astype(float) * sign
            tangent = np.einsum("nij,ni->nj", frame[:, 1:], rows[:, 16:18].astype(float)) * sign
            self.target_wrench[0] = normal.sum(axis=0)
            self.target_wrench[1] = tangent.sum(axis=0)
            on_pad = (self.region_by_geom[geoms[selected]] >= 0).any(axis=1)
            self.nonpad_object_world = (normal + tangent)[~on_pad].sum(0)
            floor = np.any(geoms[selected] == self.floor_geom, axis=1)
            self.target_wrench[2] = (normal[floor] + tangent[floor]).sum(0)
        if nf:
            triangles = surface.contact_surface_point[: 3 * nf].numpy().reshape(-1, 3, 3)
            tree = cKDTree(triangles.mean(axis=1))
            regions = self.region_by_geom[geoms].max(axis=1)
            live = (native[:, 15] > 0) & np.isin(geoms, self.target_geoms).any(axis=1)
            if (self.steps + 1) % FACE_WINDOW == 0:
                pairs = surface.contact_surface_shape_pair[:nf].numpy()
                region = self.pad_for_shape[pairs].max(axis=1)
                if np.any(region < 0):
                    raise RuntimeError("Unknown hydroelastic face")
                self.face_record = (triangles.copy(), surface.contact_surface_depth[:nf].numpy().copy(), np.zeros(nf), region, links.copy())
            for i, pad in enumerate(self.pads):
                rows = native[live & (regions == i)]
                if not len(rows):
                    continue
                face_force = rows[:, 15].astype(float)
                dist, idx = tree.query(rows[:, 3:6])
                if dist.max() > 0.00001 or len(np.unique(idx)) != len(idx):
                    raise RuntimeError("Ambiguous face correspondence")
                if self.face_record is not None:
                    self.face_record[2][idx] = face_force
                t = triangles[idx]
                basis = Rotation.from_quat(links[i, 3:]).as_matrix() @ pad.basis
                local_tri = (t - links[i, :3]) @ basis - pad.origin @ pad.basis
                frame = rows[:, 6:15].reshape(-1, 3, 3)
                sign = np.where(self.region_by_geom[rows[:, 1].astype(int)] == i, 1.0, -1.0)[:, None]
                vector = np.einsum("nk,nkj->nj", rows[:, 15:18], frame) * sign
                uvn = vector @ basis
                self.sample_native[i] = uvn.sum(0)
                front = ((frame[:, 0] * sign) @ basis)[:, 2] < -0.15
                self.sample_outside[i] = uvn[~front].sum(0)
                self.mappers[i].assign(local_tri[front], uvn[front], self.sample_vectors[pad.offset : pad.offset + pad.count])
                pts = (t + t.mean(axis=1)[:, None, :]) * 0.5
                local = Rotation.from_quat(links[i, 3:]).inv().apply(pts.reshape(-1, 3) - links[i, :3])
                ids = pad.channel[self.trees[i].query(local)[1]]
                loads[pad.offset : pad.offset + pad.count] = np.bincount(ids, weights=np.repeat(face_force / 3.0, 3), minlength=pad.count)
        self.state, self.next = self.next, self.state
        self.steps += 1
        return loads


def run(out: Path, limit: int = 0, assets_root: Path | str | None = None, object_kind: str = "cylinder") -> dict:
    out = require_fresh_output(out)
    o10_dir = asset_dir("o10", assets_root)
    c, hand_contract, scene = load_o10_config(o10_dir, object_kind)
    hand = HydroHand(o10_dir, scene, c, hand_contract)
    controls = c["controller"]
    initial, pre = c["initial_active"], c["pregrasp"]
    keys = controls["finger_inputs"]
    angles = np.array([pre[k] for k in keys], dtype=np.float64)
    command = initial.copy()
    wrist = 0.0
    region = np.zeros(6)
    region_filt = np.zeros(6)
    offsets = [p.offset for p in hand.pads]
    names = list(hand.model.body_label)
    begin = time.perf_counter()
    vector_frames = []
    rows = []
    mean = np.zeros(167)
    wrench = np.zeros((3, 3))
    tick = 0
    out.mkdir(parents=True, exist_ok=True)

    for phase, duration in c["segments"]:
        release_start = command.copy()
        clear = pre.copy()
        for key in keys:
            clear[key] = max(initial[key], pre[key] - 0.005 / c["gap_slope_m_per_rad"][key])
        for i in range(round(duration / DT)):
            if tick % WINDOW == 0:
                t = (i + 1) * DT / duration
                z = t * t * (3.0 - 2.0 * t)
                if phase == "preclose":
                    command = {k: initial[k] + z * (pre[k] - initial[k]) for k in initial}
                elif phase in ("close", "grip_hold"):
                    goal = np.asarray(controls["region_targets_N"]) * 1.45
                    rate = np.clip(0.35 * controls["gain_rad_per_N_s"] * (goal - region_filt[:5]), *controls["speed_limit_rad_s"])
                    approach = [min(controls["speed_limit_rad_s"][1], controls["approach_speed_m_s"] / c["gap_slope_m_per_rad"][k]) for k in keys]
                    rate = np.where(region[:5] < 0.1, approach, rate)
                    if phase == "grip_hold":
                        rate = rate * float(np.clip((1.0 - t) / 0.25, 0.0, 1.0))
                    angles = np.clip(angles + 0.005 * rate, controls["active_lower_rad"], controls["active_upper_rad"])
                    command.update(zip(keys, angles, strict=True))
                elif phase in ("lift", "hold", "place"):
                    command.update(zip(keys, angles, strict=True))
                elif phase == "release":
                    command = {k: release_start[k] + z * (clear[k] - release_start[k]) for k in initial}
                elif phase == "retreat":
                    blend = float(np.clip((t - 0.4) / 0.6, 0.0, 1.0))
                    blend = blend * blend * (3.0 - 2.0 * blend)
                    command = {k: clear[k] + blend * (initial[k] - clear[k]) for k in initial}
                elif phase == "settle_released":
                    command = initial.copy()
                if phase == "lift":
                    wrist = c["motion"]["lift_height_m"] * z
                if phase == "place":
                    wrist = c["motion"]["lift_height_m"] * (1.0 - z)
                if phase == "retreat":
                    wrist = c["motion"]["withdraw_height_m"] * z
                hand.command(command, wrist)
            mean += hand.step()
            qq = hand.sample_pose
            bases = np.stack([Rotation.from_quat(qq[link, 3:]).as_matrix() @ pad.basis for link, pad in zip(hand.links, hand.pads)])
            per_site = np.repeat(bases, [p.count for p in hand.pads], axis=0)
            if tick % WINDOW == 0:
                v_sum = np.zeros((167, 3))
                outer_sum = np.zeros((6, 3))
                source_sum = np.zeros((6, 3))
                other_sum = np.zeros(3)
                total_sum = np.zeros(3)
                win_start_tick = tick
                win_steps = 0
                mid_pose, mid_basis, mid_per_site = qq.copy(), bases.copy(), per_site.copy()
            v_sum += np.einsum("ci,cji->cj", hand.sample_vectors, per_site)
            outer_sum += np.einsum("pi,pji->pj", hand.sample_outside, bases)
            source_sum += np.einsum("pi,pji->pj", hand.sample_native, bases)
            other_sum += hand.nonpad_object_world
            total_sum += hand.target_wrench[:2].sum(0)
            if tick % WINDOW == WINDOW // 2:
                mid_pose, mid_basis, mid_per_site = qq.copy(), bases.copy(), per_site.copy()
            wrench += hand.target_wrench
            win_steps += 1
            tick += 1
            hit_limit = bool(limit and tick >= limit)
            if tick % WINDOW == 0 or (hit_limit and win_steps > 0):
                w_start = win_start_tick * DT
                w_end = tick * DT
                t_mid = (tick - WINDOW / 2) * DT if win_steps == WINDOW else 0.5 * (w_start + w_end)
                v = np.einsum("ci,cij->cj", v_sum, mid_per_site) / float(win_steps)
                outside_v = np.einsum("pi,pij->pj", outer_sum, mid_basis) / float(win_steps)
                source_v = np.einsum("pi,pij->pj", source_sum, mid_basis) / float(win_steps)
                vector_frames.append((t_mid, w_start, w_end, win_steps, phase, v, outside_v, source_v, mid_pose, other_sum / float(win_steps), total_sum / float(win_steps)))
                load = mean / float(win_steps)
                region = np.add.reduceat(load, offsets)
                region_filt = 0.25 * region + 0.75 * region_filt
                pose = hand.state.body_q.numpy()
                if not np.isfinite(pose).all() or not np.isfinite(load).all():
                    raise RuntimeError("Nonfinite O10 hydro trajectory")
                rows.append((tick * DT, phase, load, pose, region, wrench.copy() / float(win_steps)))
                wrench.fill(0)
                mean.fill(0)
                win_steps = 0
            if hit_limit:
                break
        if limit and tick >= limit:
            break

    full_steps = sum(round(dur / DT) for _, dur in c["segments"])
    smoke_limited = bool(limit and tick < full_steps)
    times, phases, loads, poses, regions, wrenches = map(np.array, zip(*rows))
    tt, ts_arr, te_arr, nsub_arr, ph, vec, outside, native, qq, other, total = map(np.asarray, zip(*vector_frames))
    ref = np.concatenate(
        [
            np.asarray([(np.asarray(b["position"]) + b["radius"] * np.asarray(b["normal"]) - pad.origin) @ pad.basis for b in source["balls"]])
            for pad, source in zip(hand.pads, hand.contract["surfaces"])
        ]
    )
    basis = np.stack([Rotation.from_quat(qq[:, link, 3:]).as_matrix() @ pad.basis for link, pad in zip(hand.links, hand.pads)], axis=1)
    np.savez_compressed(
        out / "signals.npz",
        time_s=tt,
        pose_time_s=tt,
        window_start_s=ts_arr,
        window_end_s=te_arr,
        window_substeps=nsub_arr.astype(np.int16),
        phase=ph,
        force_uvn_N=vec,
        valid=np.ones_like(vec, bool),
        body_pose_xyzw=qq,
        body_names=names,
        object_pose_xyzw=qq[:, hand.obj],
        channel_id=np.arange(167),
        pad_index=np.repeat(np.arange(6), [p.count for p in hand.pads]),
        basis_world=basis,
        surface_xyz_m=ref,
        taxel_uv_m=ref[:, :2],
        outside_force_uvn_N=outside,
        pad_source_force_uvn_N=native,
        other_object_force_world_N=other,
        all_object_force_world_N=total,
        object_mass_kg=c["object"]["mass"],
        object_radius_m=c["object"]["radius"],
        object_height_m=c["object"]["height"],
    )

    obj = poses[:, hand.obj]
    hold = (phases == "hold") & (times > times[phases == "hold"][-1] - 1.0) if (phases == "hold").any() else np.zeros(len(phases), dtype=bool)
    closure = np.add.reduceat(vec, offsets, axis=1) + outside - native
    world = -np.einsum("tpi,tpji->tj", native, basis)
    step_error = float(np.linalg.norm(world + other - total, axis=-1).max())
    meta: dict = dict(
        asset="o10",
        method="hydroelastic",
        action="cylinder_grasp",
        semantics="native",
        force_side="on_sensor",
        compression_sign="negative_F_n",
        physical_calibration=False,
        unit="N",
        channels=167,
        frames=len(tt),
        dt_s=DT,
        steps_executed=tick,
        expected_steps=full_steps,
        simulated_s=tick * DT,
        full_duration_s=full_steps * DT,
        run_mode="smoke" if smoke_limited else "full",
        smoke_limited=smoke_limited,
        max_same_step_world_residual_N=step_error,
        partition_error_N=float(np.abs(closure).max()),
        wall_s=time.perf_counter() - begin,
    )
    if smoke_limited or not hold.any():
        smoke_checks = dict(
            has_frames=len(tt) >= 1,
            finite_outputs=bool(np.isfinite(vec).all() and np.isfinite(qq).all()),
            closure=float(np.abs(closure).max()) < 1e-5,
            step_residual=step_error < 1e-4,
        )
        meta.update(
            smoke_checks=smoke_checks,
            smoke_passed=all(smoke_checks.values()),
            full_physical_acceptance=False,
            passed=False,
        )
    else:
        released = phases == "settle_released"
        contact = (phases == "settle") | (phases == "preclose")
        slip = obj[:, 2] - poses[:, hand.palm, 2]
        carry = np.isin(phases, ["lift", "hold"])
        grip = int(np.flatnonzero(phases == "grip_hold")[-1])
        tilt = np.degrees(np.arccos(np.clip(1 - 2 * (obj[:, 3] ** 2 + obj[:, 4] ** 2), -1, 1)))
        bottom = obj[:, 2] - vertical_extent(c["object"], obj[:, 3:])
        end = times > times[-1] - 0.15
        speed = np.linalg.norm(np.diff(obj[:, :3], axis=0), axis=1) / 0.005
        weight = c["object"]["mass"] * 9.81
        balance = wrenches[hold, :2].sum(1).mean(0) - [0.0, 0.0, weight]
        hold_v = (ph == "hold") & (tt > tt[ph == "hold"][-1] - 1.0)
        err = float(np.linalg.norm(total[hold_v].mean(0) - [0.0, 0.0, weight]) / weight)
        checks = dict(
            force_balance=float(np.linalg.norm(balance) / weight) < 0.05,
            floor_unloaded=float(np.linalg.norm(wrenches[hold, 2], axis=1).max()) < 0.01,
            hold_upright=float(tilt[hold].max()) < 15.0,
            released_upright=float(tilt[released].max()) < 15.0,
            airborne=float(bottom[hold].min()) > 0.05,
            stable_hold=float(np.linalg.norm(np.ptp(obj[hold, :3], axis=0))) < 0.003,
            carry_slip=float(np.abs(slip[carry] - slip[grip]).max()) < 0.005,
            placed=float(np.abs(bottom[end]).max()) < 0.001,
            at_rest=float(speed[end[1:]].max()) < 0.01,
            released=float(loads[released].max()) < 0.02,
            clear_pregrasp=float(loads[contact].max()) < 0.01,
            closure=float(np.abs(closure).max()) < 1e-5,
            step_residual=step_error < 1e-4,
            window_balance=err < 0.05,
        )
        full_ok = all(checks.values())
        meta.update(
            full_physical_acceptance=full_ok,
            passed=full_ok,
            checks=checks,
            hold_window_weight_error_relative=err,
            hold_non_tactile_force_world_N=other[hold_v].mean(0).tolist(),
        )
    (out / "source.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
