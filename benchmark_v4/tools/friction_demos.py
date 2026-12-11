"""Run force-driven Universa80 friction demos in the V4 Newton fixture."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic
import importlib.metadata
import json

import numpy as np

from benchmark_v4.data.io import file_hash, fingerprint, publish_json
from benchmark_v4.data.pilot import smooth
from benchmark_v4.data.protocols import Case
from benchmark_v4.data.provenance import uuid7
from benchmark_v4.data.raw import ImmutableRawWriter
from benchmark_v4.data.sensor_contract import taxel_uv_m
from benchmark_v4.paths import configure_isaac, owned_output
from benchmark_v4.tools.probe_vector_balance import extract_step
from benchmark_v4.readout.vector80.friction_protocol import (
    Demo,DEMOS,RAW_HZ,UNLOAD,DURATION,SLIP_SPEED,SLIP_CONFIRM)


def controller(demo, t, q, v, release_z):
    a, da = smooth(t, .50, .15)
    target = -.0004 * a
    target_velocity = -.0004 * da
    servo = np.array([-1e6*q[0] - 2*np.sqrt(5e4)*v[0],
                      -1e6*q[1] - 2*np.sqrt(5e4)*v[1], 0., -q[3] - .002*v[3]])
    load = np.zeros(4)
    damper = np.zeros(4)
    if t < .65 or t >= UNLOAD:
        if t >= UNLOAD:
            a, da = smooth(t, UNLOAD, .30)
            target, target_velocity = release_z*(1-a), -release_z*da
        servo[2] = 1e6*(target-q[2]) + 2*np.sqrt(5e4)*(target_velocity-v[2])
    else:
        load[2] = -demo.normal_N * smooth(t, .65, .20)[0]
        damper[2] = -100.*v[2]
    if t >= .65:
        servo[[0,1,3]] = 0.
        damper[:2] = -8.*v[:2]
        damper[3] = -.0005*v[3]
    pos = smooth(t, 1., .45)[0] - smooth(t, 1.72, .19)[0]
    neg = smooth(t, 2.02, .45)[0] - smooth(t, 2.74, .19)[0] if demo.reverse else 0.
    load[:2] = np.asarray(demo.drive_axis)*demo.peak_N*(pos-neg)
    load[3] = demo.peak_Nm*(pos-neg)
    return load, damper, np.clip(servo, [-1000]*3+[-1], [1000]*3+[1])


def sample_contacts(solver, v, all_velocity, center, method):
    from isaac_tacforge.backends.rigid import solved_contacts

    vectors = np.zeros((80, 3))
    moments = np.zeros(3)
    rows = []
    for i, point, frame, f, torque, gap, fn, g0, g1, mu in solved_contacts(solver, np.zeros(3), np.eye(3)):
        arm = point - center
        vo = v[:3] + np.cross([0., 0., v[3]], arm)
        vs = np.array([0., 0., all_velocity[i] if method == 'spring_balls' else 0.])
        relative = vo - vs
        vt = relative - np.dot(relative, frame[0])*frame[0]
        vectors[i] += f
        moments += np.cross(arm, f) + torque
        rows.append(np.r_[i, point, f, torque, gap, fn, frame[0], vt, mu, g0, g1])
    return vectors, moments, rows


def cpu_balance(solver, dt, vid, before, after):
    import mujoco

    model, data = solver.mj_model, solver.mj_data
    mass = np.empty((model.nv,model.nv),dtype=float)
    mujoco.mj_fullM(model,mass,data.qM)
    native = data.qfrc_constraint[vid]
    reference = (mass@data.qacc-data.qfrc_smooth)[vid]
    integrated = (mass@((after-before)/dt)-data.qfrc_smooth)[vid]
    limit = np.maximum(1e-5,.01*abs(reference))
    return dict(constraint_N=native[:3].copy(),acceleration_reference_N=reference[:3],
                solve_residual_N=(reference-native)[:3],integrated_residual_N=(integrated-native)[:3],
                limit_N=limit[:3],passed=(abs(reference-native)<=limit)[:3],
                yaw_residual_Nm=float((reference-native)[3]),
                solver_iterations=int(data.solver_niter.max()),contacts=int(data.ncon))


def run(key, method, output, device, share_gpu=False, native_cpu=False, load_feedback=False,
        sensor_profile=None, normal_load_N=None, solver_tolerance=None, solver_precision=None):
    demo = DEMOS[key]
    if normal_load_N is not None:
        if key != 'ramp_high' or not np.isfinite(normal_load_N) or normal_load_N <= 0:
            raise ValueError('Load sensitivity is available on the ramp_high anchor only')
        demo = replace(demo, normal_N=float(normal_load_N))
    if native_cpu and device != 'cpu':
        raise ValueError('--native-cpu requires --device cpu')
    if device != 'cpu':
        from benchmark_v4.run import require_idle_gpu
        require_idle_gpu(allow_shared=share_gpu)
    project = configure_isaac('isaac_'+method)
    case = Case(id=key, task='D1', shape='flat', size_m=(.010,.008,.002),
                duration_s=DURATION, fixture_profile='motion_v2', load_N=demo.normal_N,
                collision_source='mujoco' if native_cpu else 'mjwarp',
                execution='eager', contact_profile='smooth10um',
                epa_contact_fix=method=='rigid' and not native_cpu)
    epa = None
    if case.epa_contact_fix:
        from benchmark_v4.physics.contact_compat import install
        epa = install(output.parent/'friction_epa_cache')
    from isaac_tacforge.config import digest
    from benchmark_v4.physics.universa import flat_case, plan
    from benchmark_v4.physics.isaac_fixture import build
    from benchmark_v4.physics.isaac import geometry
    from mujoco_warp._src.types import DisableBit

    sensor = plan(method, flat_case())['sensor']
    backend = 'MuJoCo float64 CPU' if native_cpu else 'MJWarp'
    sensor['solver'].update(dt_s=case.dt_s, collision_pipeline=backend, warmstart=False)
    sensor['contact'].update(solimp=[0., .95, 1e-5, .5, 2.], regularization_profile=case.contact_profile)
    if method == 'spring_balls':
        sensor['solver']['tolerance'] = 1e-10
    if solver_tolerance is not None:
        if not np.isfinite(solver_tolerance) or solver_tolerance<=0:
            raise ValueError('Solver tolerance must be positive and finite')
        sensor['solver']['tolerance'] = float(solver_tolerance)
    if solver_precision is not None:
        if solver_precision!='fp64_directional_objective_v2' or native_cpu or device=='cpu' or solver_tolerance is None:
            raise ValueError('Precision candidate requires GPU MJWarp and an explicit solver tolerance')
        sensor['solver']['line_search_precision_candidate']=solver_precision
        # The opt-in implementation operates on a dense Jacobian. AUTO becomes
        # sparse for the 80 slider model; declare the candidate choice explicitly.
        sensor['solver']['jacobian']='dense'
    if sensor_profile is not None:
        from benchmark_v4.physics.friction_profiles import spring_sensor
        sensor = spring_sensor(sensor, sensor_profile)
    sensor.pop('sensor_config_hash', None)
    sensor['sensor_config_hash'] = digest(sensor)
    m, solver, _, contacts, s0, s1, ctl, info = build(
        case, project, method, sensor_config=sensor, device=device, native_cpu=native_cpu,
        solver_tolerance=solver_tolerance,jacobian='dense' if solver_precision is not None else None)
    precision_metadata=None
    if solver_precision is not None:
        from benchmark_v4.physics.mjwarp_line_precision import install
        precision_metadata,_=install(solver)
    compiled_contact = None
    if sensor_profile is not None:
        from benchmark_v4.physics.friction_profiles import verify_compiled_contact
        compiled_contact = verify_compiled_contact(solver.mj_model, sensor)
    if native_cpu:
        import mujoco
        solver.mj_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_WARMSTART)
        effective_tolerance = float(solver.mj_model.opt.tolerance)
    else:
        solver.mjw_model.opt.disableflags |= DisableBit.WARMSTART
        effective_tolerance = float(solver.mjw_model.opt.tolerance.numpy()[0])
    vid = np.arange(info['vstart'], info['vstart']+4)
    mj = solver.mj_model
    jids = mj.dof_jntid[vid]
    limited = mj.jnt_limited[jids].astype(bool)
    bounds = mj.jnt_range[jids][limited]
    if mj.neq or mj.dof_frictionloss[vid].any():
        raise ValueError('Cannot isolate indenter contact force from other constraint forces')
    dt = case.dt_s
    protocol = dict(case=case.metadata(), demo=asdict(demo), unload_s=UNLOAD, load_feedback=load_feedback,
                    sensor_config_hash=sensor['sensor_config_hash'])
    uid = uuid7()
    writer = ImmutableRawWriter(output, fingerprint(protocol), 'isaac_'+method, uid)
    output.mkdir(parents=True, exist_ok=True)
    writer.json('config.json', dict(
        uuid=uid, scenario=case.metadata(), demo=asdict(demo), sensor=sensor,
        effective_tolerance=effective_tolerance, device=device, solver_precision=precision_metadata,
        sensor_profile=sensor_profile, compiled_contact=compiled_contact,
        runtime={package: importlib.metadata.version(package)
                 for package in ('isaacsim','newton','warp-lang','mujoco','mujoco-warp')},
        backend='Newton SolverMuJoCo + '+backend, verified_sensor_geometry='Universa80 V4 CAD',
        native_hz=RAW_HZ, sample_phase='pre-integration pose and solved forces on [t, t+dt]',
        controller='explicit joint forces and torques; no in-run pose or velocity writes',
        load_feedback=dict(enabled=load_feedback, start_s=.9, integral_gain_s_inv=35.,
                           limit_N=.05, measurement='previous-step normal tool contact constraint'),
        epa=epa, physics_dt_s=dt, unload_s=UNLOAD, source_sha256=file_hash(Path(__file__)),
        force_semantics='force on sensor in u/v/n; torque about the actual indenter center',
        native_contact_columns=['element', 'world_position_m[3]', 'force_on_sensor_N[3]',
            'torque_at_contact_on_sensor_Nm[3]', 'distance_m', 'local_Fn_N', 'normal_world[3]',
            'relative_tangent_velocity_world_mps[3]', 'native_friction[2]', 'shape_ids[2]']))
    shapes = info['scene']+[p | dict(body=info['body'],role='indenter') for p in geometry(case)]
    writer.json('scene.json', dict(body_labels=m.body_label, shapes=shapes, indenter_body=info['body']))
    writer.npz('native/reference.npz',taxel_uv_m=taxel_uv_m())
    force = np.zeros(m.joint_dof_count, dtype=np.float32)
    nsteps, stride = round(DURATION/dt), round(1/(RAW_HZ*dt))
    state, records, ends = [], [], [0]
    release_z = None
    correction = 0.
    previous_normal = 0.
    started = monotonic()
    try:
        for k in range(nsteps):
            t = k * dt
            pose = s0.joint_q.numpy()[vid].astype(float)
            v = s0.joint_qd.numpy().astype(float)
            if not np.isfinite(pose).all() or not np.isfinite(v).all():
                raise ValueError(f'Nonfinite fixture state at {t:.5f} s')
            if t >= UNLOAD and release_z is None:
                release_z = pose[2]
            load, damper, servo = controller(demo,t,pose,v[vid],release_z)
            if load_feedback and .9 <= t < UNLOAD:
                correction = float(np.clip(correction+35.*dt*(demo.normal_N-previous_normal),-.05,.05))
            else:
                correction = 0.
            feedback = np.array([0.,0.,-correction,0.])
            force[vid] = load + damper + servo + feedback
            ctl.joint_f.assign(force)
            s0.clear_forces()
            sample = k % stride == 0
            if sample:
                body_q = s0.body_q.numpy().copy()
                center = body_q[info['body'],:3]
            solver.step(s0,s1,ctl,contacts,dt)
            if load_feedback:
                previous_normal = float(solver.mj_data.qfrc_constraint[vid[2]]) if native_cpu else float(
                    solver.mjw_data.qfrc_constraint.numpy()[0,vid[2]])
            if sample:
                if np.any(pose[limited] <= bounds[:,0]+.01) or np.any(pose[limited] >= bounds[:,1]-.01):
                    raise ValueError(f'Tool approached a joint stop at {t:.5f} s')
                vector, moment, rows = sample_contacts(solver,v[vid],v,center,method)
                if native_cpu:
                    diag = cpu_balance(solver,dt,vid,v,solver.mj_data.qvel.copy())
                    yaw_constraint = float(solver.mj_data.qfrc_constraint[vid[3]])
                else:
                    diag = extract_step(solver,dt,vid,v,s1.joint_qd.numpy().astype(float))
                    yaw_constraint = float(solver.mjw_data.qfrc_constraint.numpy()[0,vid[3]])
                state.append(dict(time_s=t, qpos=pose, qvel=v[vid], body_q=body_q,
                    applied_load=load, damping_load=damper, servo_load=servo, feedback_load=feedback,
                    force_uvn_N=vector,
                    sensor_moment_Nm=moment, constraint_yaw_Nm=yaw_constraint, **diag))
                if method == 'spring_balls':
                    ball_slots = np.arange(vid[0])
                    state[-1]['spring_q_m'] = s0.joint_q.numpy()[ball_slots].copy()
                    state[-1]['spring_velocity_mps'] = v[ball_slots].copy()
                records.extend(rows)
                ends.append(len(records))
            s0,s1 = s1,s0
            if k % round(.50/dt) == 0:
                print(f'{key}/{method} t={t:.2f}s wall={monotonic()-started:.1f}s',flush=True)
        times = float(solver.mj_data.time if native_cpu else solver.mjw_data.time.numpy()[0])
        if abs(times-DURATION) > .005:
            raise ValueError(f'Unexpected native end time {times}')
        arrays = {name: np.asarray([row[name] for row in state]) for name in state[0]}
        if not all(np.isfinite(x).all() for x in arrays.values()):
            raise ValueError('Nonfinite sampled channels')
        writer.npz('native/state.npz', **arrays)
        writer.npz('native/contacts.npz', records=np.asarray(records).reshape(-1,22), offsets=np.asarray(ends))
        raw = writer.publish(dict(status='CAPTURE_COMPLETE'))
    except Exception as error:
        writer.preserve_failure(dict(error=str(error), samples=len(state)))
        raise
    receipt = dict(uuid=uid, demo=key, method=method, raw=str(raw), device=device,
                   steps=nsteps, samples=len(state), native_end_s=times, wall_s=monotonic()-started,
                   raw_manifest_sha256=file_hash(raw/'hashes.json'))
    publish_json(output/'capture.json',receipt)
    return receipt


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--demo', required=True, choices=DEMOS)
    p.add_argument('--method', choices=('rigid','spring_balls'), default='rigid')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--device', choices=('cpu','cuda:0'), default='cuda:0')
    p.add_argument('--share-gpu', action='store_true')
    p.add_argument('--native-cpu', action='store_true', help='Use the float64 MuJoCo backend of Newton')
    p.add_argument('--load-feedback', action='store_true', help='Use solved normal force feedback during loaded motion')
    from benchmark_v4.physics.friction_profiles import SPRING_PROFILE
    p.add_argument('--sensor-profile', choices=(SPRING_PROFILE,))
    p.add_argument('--normal-load-N', type=float, help='Explicit ramp_high load sensitivity; saved in protocol')
    p.add_argument('--solver-tolerance', type=float, help='Explicit numerical sensitivity, no contact/material change')
    p.add_argument('--solver-precision', choices=('fp64_directional_objective_v2',))
    a = p.parse_args()
    print(json.dumps(run(a.demo,a.method,owned_output(a.output),a.device,a.share_gpu,a.native_cpu,a.load_feedback,
                         a.sensor_profile,a.normal_load_N,a.solver_tolerance,a.solver_precision),indent=2))
