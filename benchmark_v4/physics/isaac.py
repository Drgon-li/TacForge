"""Stage-1 Newton physics in the existing Isaac Sim environment; no PhysX step.

The same canonical geometry and timed commands as the MuJoCo pilot are used.
FEM inherits the accepted v35 floating-frame, material and area-contact solver.
This entry admits spatial/press tasks only; B1/D1 are deliberately not asserted.
"""
import argparse, importlib, json, os, platform, sys, time
from pathlib import Path
import numpy as np
from benchmark_v4.data.pilot import command, half_height, pilot
from benchmark_v4.data.provenance import hash_json, uuid7, source_inventory
from benchmark_v4.data.raw import ImmutableRawWriter

def geometry(s):
    if hasattr(s,'head_key'):
        from benchmark_v4.data.universa_heads import parts
        return parts(s)
    if s.shape == 'sphere':
        return [dict(type='sphere', radius=s.radius_m, position=[0, 0, 0])]
    size = (0.002, 0.004, 0.002) if s.shape in ('dual', 'single') else (0.012, 0.003, 0.004) if s.shape == 'bar' else s.size_m
    c, sn = (np.cos(s.yaw_rad), np.sin(s.yaw_rad))
    return [dict(type='box', half=(np.array(size) / 2).tolist(), position=[c * x, sn * x, 0], quat_xyzw=[0, 0, np.sin(s.yaw_rad / 2), np.cos(s.yaw_rad / 2)]) for x in ([-s.spacing_m / 2, s.spacing_m / 2] if s.shape == 'dual' else [0.0])]

def run(method, s, output, project, steps=None, iterations=None, initial_snapshot=None, hydro_profile=None, sensor='universa80', device='cuda:0'):
    if s.task not in ('A1', 'A2', 'A3', 'C1'):
        raise ValueError('force/slip controller not admitted on this new adapter')
    started = time.perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    frozen = Path(project) / 'runtime'
    sys.path.insert(0, str(frozen))
    import warp as wp, newton
    from isaac_tacforge.config import scenario_plan, digest
    if sensor == 'universa80':
        from benchmark_v4.physics.universa import plan as universa_plan
        plan = universa_plan(method, s)
        cfg, p = plan['sensor'], plan['protocol']
        uv = np.asarray(cfg['layout']['uv_m'])
    else:
        raise ValueError('unknown sensor')
    advance_command = command
    if sensor == 'universa80':
        from benchmark_v4.physics.universa import command as advance_command
    wp.init()
    wp.set_device(device)
    dt = cfg['solver']['dt_s']
    stride = round(0.005 / dt)
    assert abs(stride * dt - 0.005) < 1e-12
    continuum = method == 'flex'
    if continuum:
        from benchmark_v4.physics.isaac_continuum import build
        from benchmark_v4.physics.universa import attach_fem
        m, pipe, solver, s0, s1, ctl, info = build(plan, device, **({'sensor_attachment':attach_fem} if sensor == 'universa80' else {}))
        contacts = pipe.contacts()
        ac = solver.area_contact
        origin = importlib.import_module('floating_origin').FloatingOrigin(m, solver, s0, s1, info['indenter_body'])
        rest = info['rest']
        tet = info['tet']
        det0 = np.linalg.det(np.stack([rest[tet[:, j]] - rest[tet[:, 0]] for j in (1, 2, 3)], 2))
    else:
        from benchmark_v4.physics.isaac_discrete import build
        from isaac_tacforge.backends.rigid import solved_contacts
        from benchmark_v4.physics.universa import attach_discrete
        m, solver, pipe, contacts, s0, s1, ctl, info = build(plan, device, **({'sensor_attachment':attach_discrete} if sensor == 'universa80' else {}))
    t0 = 0.0
    initialization = None
    if initial_snapshot is not None:
        if not continuum or steps != 1500:
            raise ValueError('fixed 1500-step FEM hold-refinement diagnostic only')
        original = json.loads((Path(initial_snapshot) / 'report.json').read_text())
        source = Path(original['raw'])
        old = np.load(source / 'native/state.npz')
        k = int(np.argmin(abs(old['time_s'] - 1.5)))
        for state in (s0, s1):
            state.body_q.assign(old['body_q'][k])
            state.particle_q.assign(old['points_m'][k])
            state.body_qd.zero_()
            state.particle_qd.zero_()
        solver.body_q_prev.assign(old['body_q'][k])
        solver.body_inertia_q.assign(old['body_q'][k])
        solver.particle_q_prev.assign(old['points_m'][k])
        solver.inertia.assign(old['points_m'][k])
        t0 = 1.5
        initialization = dict(source_uuid=source.name, source_time_s=float(old['time_s'][k]), velocities='explicitly zero for both refinement branches', vbd_pose_and_particle_histories_restored=True, scope='same-geometry stationary restart; tests hold refinement, not full-trajectory convergence')
    scenario_meta=s.metadata()
    if sensor == 'universa80':
        scenario_meta['physics_dt_s']=dt
        p['common_scenario']=scenario_meta
    uid = uuid7()
    if sensor == 'universa80':
        cfg.pop('sensor_config_hash', None)
        cfg['sensor_config_hash'] = digest(cfg)
        plan['scenario_hash'] = digest(p)
    writer = ImmutableRawWriter(output, hash_json(s.metadata()), 'isaac_' + method, uid)
    config = dict(stage='pilot', method='isaac_' + method, uuid=uid, physical_fingerprint=hash_json(s.metadata()), scenario=scenario_meta, resolved_plan=plan, contact_backend='Newton ' + newton.__version__, runtime='Isaac Sim 6.0.1 environment; timeline/PhysX not stepped', response_model='native ' + ('two-way GripperVBD area-contact extension' if continuum else 'SolverMuJoCo / MJWarp'), coupling_mode='two_way_dynamic_three_axis_servo', physics_dt_s=dt, native_hz=200, cnn_hz=100, substeps_per_native_sample=stride, collision_update_hz=1 / dt, snapshot='post-solve state and final area-contact read at t+dt; command evaluated at t' if continuum else 'pre-integration state and solved contact interval [t,t+dt]', source=source_inventory(Path(__file__).parent), inherited_source=source_inventory(frozen), stage2_authorized=False, physical_accuracy_accepted=False)
    config.update(sensor_id=sensor, device=device, runtime_diagnostic_only=device == 'cpu', optimization='reference uncaptured stepping' if sensor == 'universa80' else 'inherited stepping')
    config['initialization'] = initialization
    writer.json('config.json', config)
    targets = ctl.joint_target_pos.numpy().copy()
    qstart = info['guide_q_index']
    initial = np.r_[s.uv_m, 0.0004]
    rows = []
    native = []
    offsets = [0]
    surface_tri = []
    surface_depth = []
    surface_offsets = [0]
    forces = []
    force_vectors = []
    count = min(steps or round(s.duration_s / dt), round(s.duration_s / dt))
    failure = None
    for k in range(count):
        t = t0 + k * dt
        sample = k % stride == 0
        pos, vel = advance_command(s, t)
        targets[qstart:qstart + 3] = pos - initial
        ctl.joint_target_pos.assign(targets)
        if sample:
            q = s0.body_q.numpy().copy()
            qd = s0.body_qd.numpy().copy()
            points = s0.particle_q.numpy().copy() if continuum else q[:, :3].copy()
        s0.clear_forces()
        if continuum:
            origin.begin()
            pipe.collide(s0, contacts)
            ac.collide(s0)
            solver.step(s0, s1, ctl, contacts, dt)
            for key in ('body_q', 'body_qd', 'particle_q', 'particle_qd'):
                wp.copy(getattr(s0, key), getattr(s1, key))
            origin.end()
        else:
            if method != 'spring_balls':
                pipe.collide(s0, contacts)
            if method == 'hydroelastic' and int(contacts.rigid_contact_count.numpy()[0]) > contacts.rigid_contact_max:
                raise RuntimeError('hydro rigid contact overflow; refusing truncated solve')
            if sample and method == 'hydroelastic':
                hs = pipe.hydroelastic_sdf
                if any((int(a.numpy()[0]) > b.shape[0] for a, b in zip(hs.iso_buffer_counts, hs.iso_buffer_coords))):
                    raise RuntimeError('hydro buffer overflow')
                sf = hs.get_contact_surface()
                n = int(sf.face_contact_count.numpy()[0])
                if n > sf.max_num_face_contacts:
                    raise RuntimeError('hydro face overflow')
                surface_tri.append(sf.contact_surface_point.numpy()[:3 * n].reshape(-1, 3, 3).copy())
                surface_depth.append(sf.contact_surface_depth.numpy()[:n].copy())
                surface_offsets.append(surface_offsets[-1] + n)
            solver.step(s0, s1, ctl, contacts, dt)
            s0, s1 = (s1, s0)
        if sample:
            if continuum:
                q = s0.body_q.numpy().copy()
                qd = s0.body_qd.numpy().copy()
                points = s0.particle_q.numpy().copy()
            row = dict(time_s=t + dt if continuum else t, command_time_s=t, body_q=q, body_qd=qd, actual_position_m=q[info['indenter_body'], :3], command_position_m=pos + [0, 0, half_height(s)], command_velocity_mps=vel, points_m=points)
            if continuum:
                row['tet_J'] = np.linalg.det(np.stack([points[tet[:, j]] - points[tet[:, 0]] for j in (1, 2, 3)], 2)) / det0
                row['particle_velocity_mps'] = s0.particle_qd.numpy().copy()
                row['region_load_N'] = ac.loads.numpy().copy()[0]
                row['pad_force_on_indenter_world_N'] = ac.pad_force.numpy().copy()[0]
                forces.append(ac.sample_normal.numpy().copy())
                force_vectors.append(ac.samples.numpy().copy())
                if row['tet_J'].min() <= 0:
                    failure = 'inverted tetrahedron'
            else:
                for e, cp, frame, f, torque, gap, fn, g0, g1, mu in solved_contacts(solver, np.zeros(3), np.eye(3)):
                    native.append([e, *cp, *f, *torque, gap, fn, g0, g1, *frame.ravel()])
                offsets.append(len(native))
            rows.append(row)
            if not np.isfinite(points).all():
                failure = 'nonfinite state'
        if k % 500 == 0:
            progress = dict(method=method, scenario=s.id, step=k, total=count, physical_s=t, wall_s=time.perf_counter() - started)
            (output / 'progress.json').write_text(json.dumps(progress))
            print(json.dumps(progress), flush=True)
        if failure:
            break
    wp.synchronize()
    arrays = {key: np.asarray([r[key] for r in rows]) for key in rows[0]}
    writer.npz('native/state.npz', **arrays)
    ref = dict(taxel_uv_m=uv)
    if continuum:
        ref.update(points_m=rest, top=info['top'].reshape(-1), bottom=info['bottom'], surface_triangles=info['pad_tri'], tetrahedra=tet, sample_ids=ac.ids.numpy(), sample_weights=ac.w.numpy(), sample_area_m2=ac.area.numpy(), sample_owner=ac.owner.numpy())
        writer.npz('native/surface_force.npz', sample_normal_force_N=np.asarray(forces), sample_force_on_indenter_world_N=np.asarray(force_vectors))
    else:
        writer.npz('native/contacts.npz', records=np.asarray(native).reshape(-1, 23), offsets=np.asarray(offsets))
    if sensor == 'universa80':
        from benchmark_v4.data.sensor_contract import sensor_definition
        ref['taxel_surface_xyz_m'] = np.asarray(sensor_definition()['layout']['surface_xyz_m'])
    writer.npz('native/reference.npz', **ref)
    if method == 'hydroelastic':
        writer.npz('native/hydro_surface.npz', triangles_m=np.concatenate(surface_tri), depth_m=np.concatenate(surface_depth), offsets=np.asarray(surface_offsets))
    writer.json('scene.json', dict(shapes=info.get('scene', p['geometry_parts']), body_labels=m.body_label, indenter_body=info['indenter_body'], layout=cfg['layout']))
    writer.json('semantics.json', dict(contact_columns='0 element,1:4 position m,4:7 force on sensor N,7:10 torque Nm,10 gap m,11 contact-normal N,12:14 geom IDs,14:23 contact frame', points='FEM particle positions m; other methods body origins m, not sensor element positions. Shapes and body_q define element geometry.', force='native solver; local contact-normal magnitude and sensor-axis projection are separate', continuum='sample_normal_force_N is local contact-normal force N; sample_force_on_indenter_world_N is equal/opposite of sensor force, in world N. Neither is pressure. State and force are final-solve t+dt.', hydro='native SDF interface depth m; not material displacement or pressure; solver force separately preserved', unsupported=['independent B1 force label', 'D1 slip controller', 'hardware calibration']))
    complete = failure is None and count == round(s.duration_s / dt)
    raw = writer.publish(dict(status='CAPTURE_COMPLETE' if complete else 'DIAGNOSTIC_PREFIX', failure=failure, physical_accuracy_accepted=False))
    report = dict(raw=str(raw), method='isaac_' + method, scenario=s.id, complete=complete, failure=failure, samples=len(rows), wall_s=time.perf_counter() - started, source_kind='dynamic_physics', stage='pilot', physical_accuracy_accepted=False)
    if continuum:
        report['minimum_tet_J'] = float(arrays['tet_J'].min())
    (output / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    return report
