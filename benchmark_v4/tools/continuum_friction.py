"""Native Universa80 FEM and hydroelastic shear and torsion demos."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import json
from time import monotonic

import numpy as np

from benchmark_v4.data.io import file_hash, fingerprint, publish_json
from benchmark_v4.data.pilot import smooth
from benchmark_v4.data.protocols import Case
from benchmark_v4.data.provenance import uuid7
from benchmark_v4.data.raw import ImmutableRawWriter
from benchmark_v4.data.sensor_contract import taxel_uv_m
from benchmark_v4.paths import configure_isaac, owned_output
from benchmark_v4.tools.friction_demos import DEMOS, controller as common_controller


@dataclass(frozen=True)
class Timeline:
    approach: tuple = (.025, .145)
    preload: tuple = (.145, .245)
    positive: tuple = (.29, .365, .555, .62)
    reverse: tuple = (.655, .73, .915, .98)
    unload: tuple = (1.01, 1.12)
    end: float = 1.26


COMPACT = Timeline()
COMMON = Timeline(approach=(.50, .65), preload=(.65, .85), positive=(1., 1.45, 1.72, 1.91),
                  reverse=(2.02, 2.47, 2.74, 2.93), unload=(3.15, 3.45), end=3.65)
PROTOCOLS = {'continuum_compact': COMPACT, 'common': COMMON}


def pulse(t, interval):
    a,b,c,d = interval
    return smooth(t,a,b-a)[0]-smooth(t,c,d-c)[0]


def drive(demo, protocol, t, q, v, release_z):
    if protocol is COMMON:
        load, damper, servo = common_controller(demo,t,q,v,release_z)
        if t<protocol.approach[1]:
            servo[2] = max(servo[2],-demo.normal_N)
        return load, damper, servo
    approach_end = protocol.approach[1]
    unload = protocol.unload[0]
    load = np.zeros(4)
    damping = np.zeros(4)
    servo = np.zeros(4)
    if t < approach_end or t >= unload:
        start,end = protocol.approach if t<approach_end else protocol.unload
        a, da = smooth(t,start,end-start)
        z, dz = (-.0004*a,-.0004*da) if t<approach_end else (release_z*(1-a),-release_z*da)
        servo[2] = 1e6*(z-q[2]) + 2*np.sqrt(5e4)*(dz-v[2])
        if t < approach_end:
            servo[2] = max(servo[2],-demo.normal_N)
    else:
        start,end = protocol.preload
        load[2] = -demo.normal_N*smooth(t,start,end-start)[0]
        damping[2] = -100.*v[2]
    if t < approach_end:
        servo[:2] = -1e6*q[:2]-2*np.sqrt(5e4)*v[:2]
        servo[3] = -q[3]-.002*v[3]
    else:
        damping[:2] = -8.*v[:2]
        damping[3] = -.0005*v[3]
    level = pulse(t,protocol.positive)
    if demo.reverse:
        level -= pulse(t,protocol.reverse)
    load[:2] = np.asarray(demo.drive_axis)*demo.peak_N*level
    load[3] = demo.peak_Nm*level
    return load,damping,np.clip(servo,[-1000]*3+[-1],[1000]*3+[1])


def backend(method, case, project, solver_tolerance=None, floating_frame=False, solver_precision=None):
    if method=='flex':
        if solver_precision is not None:
            raise ValueError('MJWarp precision candidate does not apply to VBD')
        if solver_tolerance is not None:
            raise ValueError('FEM uses a fixed VBD iteration contract, not an MJWarp tolerance')
        from benchmark_v4.physics.flex_gpu import FlexGPU
        return FlexGPU(case,project,execution='eager',rotation_math='stable',universa=True,floating_frame=floating_frame)
    if floating_frame:
        raise ValueError('Floating frame candidate only applies to FEM')
    from benchmark_v4.physics.method_samples import MethodGPU
    from benchmark_v4.physics.universa import flat_case, plan
    sensor = plan('hydroelastic',flat_case())['sensor']
    sensor['solver']['collision_pipeline'] = 'newton'
    result=MethodGPU(case,project,method,solver_tolerance=solver_tolerance,sensor_config=sensor)
    if solver_precision is not None:
        if solver_precision!='fp64_directional_objective_v2' or solver_tolerance is None:
            raise ValueError('Precision candidate requires a named implementation and explicit tolerance')
        from benchmark_v4.physics.mjwarp_line_precision import install
        result.runtime['solver_precision'],_=install(result.solver)
    return result


def run(key, method, output, protocol_id, steps=None, share_gpu=False, solver_tolerance=None, floating_frame=False, solver_precision=None):
    from benchmark_v4.run import require_idle_gpu

    require_idle_gpu(allow_shared=share_gpu)
    demo = DEMOS[key]
    phase = PROTOCOLS[protocol_id]
    dt = .0001 if method=='flex' else .00005
    case = Case(id=key,task='D1',shape='flat',size_m=(.010,.008,.002),
                duration_s=phase.end,dt_s=dt,execution='eager',collision_source='newton',
                load_N=demo.normal_N,slip_kind='rotation' if key=='yaw' else 'translation')
    project = configure_isaac('isaac_'+method)
    if solver_tolerance is not None and (not np.isfinite(solver_tolerance) or solver_tolerance<=0):
        raise ValueError('Solver tolerance must be positive and finite')
    solver = backend(method,case,project,solver_tolerance,floating_frame,solver_precision)
    if solver.dt!=dt:
        raise ValueError('Built simulation step differs from the declared case')
    protocol = dict(scenario=case.metadata(),demo=asdict(demo),timeline=asdict(phase),
                    protocol_id=protocol_id,controller='four-DOF external wrench, gain-35 normal feedback')
    full_steps = round(phase.end/dt)
    count = full_steps if steps is None else min(steps,full_steps)
    stride = round(.005/dt)
    uid = uuid7()
    writer = ImmutableRawWriter(output,fingerprint(protocol),'isaac_'+method,uid)
    started = monotonic()
    state, contacts, ends = [], [], [0]
    release_z = None
    correction = 0.
    previous_reaction = 0.
    if method=='flex':
        ref = solver.reference_extra()
        top = ref['top']
    else:
        ref = {}
    writer.json('config.json',dict(
        **protocol,**solver.config(),uuid=uid,method=method,native_hz=200,
        source_sha256=file_hash(Path(__file__)),
        contact_columns='id xyz force_on_sensor gap normal_load contact_frame geom_pair tool_velocity sensor_velocity relative_tangent_velocity',
        force_units='N and N*m, sensor frame u/v/n; outward +n; compression=-Fn'))
    writer.npz('native/reference.npz',taxel_uv_m=taxel_uv_m(),**ref)
    solver.save(writer)
    try:
        for k in range(count):
            t = k*dt
            q, v = solver.state()
            if not np.isfinite(q).all() or not np.isfinite(v).all():
                raise ValueError(f'Nonfinite dynamics at t={t:g} s')
            if t>=phase.unload[0] and release_z is None:
                release_z = q[2]
            load,damper,servo = drive(demo,phase,t,q,v,release_z)
            if phase.preload[1] <= t < phase.unload[0] and k % stride == 0:
                correction = float(np.clip(correction+35.*stride*dt*(demo.normal_N-previous_reaction),-.05,.05))
            elif t>=phase.unload[0]:
                correction = 0.
            feedback = np.array([0.,0.,-correction,0.])
            applied = load+damper+servo+feedback
            sample = k%stride==0
            stepped = solver.step(applied,sample)
            if sample:
                z, packed = stepped
                previous_reaction = float(z['qfrc_constraint'][2])
                if method=='flex':
                    z['top_points_m'] = z.pop('points_m')[top].copy()
                    z['minimum_tet_J'] = float(z.pop('tet_J').min())
                    z.pop('particle_velocity_mps')
                if not all(np.isfinite(value).all() for value in z.values()):
                    raise ValueError(f'Nonfinite native sample at {t:g}')
                state.append(dict(time_s=t,qpos=q,qvel=v,applied_load=load,damping_load=damper,
                                  servo_load=servo,feedback_load=feedback,
                                  other_constraints_excluded=solver.constraints_clear(q),**z))
                contacts.extend(packed)
                ends.append(len(contacts))
            if k%round(.05/dt)==0:
                row = dict(step=k,steps=count,time_s=t,wall_s=monotonic()-started,
                           contact_rows=ends[-1]-ends[-2] if len(ends)>1 else 0,
                           normal_reaction_N=previous_reaction,xyz_yaw=q.tolist())
                (output/'progress.json').write_text(json.dumps(row)+'\n')
                print(json.dumps(row),flush=True)
        clock = solver.finish()
        if abs(clock-count*dt)>.005:
            raise ValueError(f'Unexpected native end clock {clock:g}')
        writer.npz('native/state.npz',**{name:np.asarray([r[name] for r in state]) for name in state[0]})
        writer.npz('native/contacts.npz',records=np.asarray(contacts).reshape(-1,29),offsets=np.asarray(ends))
        if method=='hydroelastic':
            solver.save_extra(writer)
        complete = count==full_steps
        raw = writer.publish(dict(status='CAPTURE_COMPLETE' if complete else 'DIAGNOSTIC_PREFIX'))
    except Exception as error:
        writer.preserve_failure(dict(error=str(error),samples=len(state)))
        raise
    receipt = dict(uuid=uid,method=method,demo=key,raw=str(raw),complete=complete,
                   samples=len(state),steps=count,duration_s=count*dt,wall_s=monotonic()-started,
                   raw_hashes_sha256=file_hash(raw/'hashes.json'))
    publish_json(output/'capture.json',receipt)
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',required=True,choices=('flex','hydroelastic'))
    p.add_argument('--demo',required=True,choices=DEMOS)
    p.add_argument('--protocol',default='continuum_compact',choices=PROTOCOLS)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--steps',type=int)
    p.add_argument('--share-gpu',action='store_true')
    p.add_argument('--solver-tolerance',type=float)
    p.add_argument('--solver-precision',choices=('fp64_directional_objective_v2',))
    p.add_argument('--floating-frame',action='store_true',help='Opt-in numerical rotation-frame diagnostic')
    a=p.parse_args()
    if a.steps is not None and a.steps<=0:
        p.error('--steps must be positive')
    run(a.demo,a.method,owned_output(a.output),a.protocol,a.steps,a.share_gpu,a.solver_tolerance,a.floating_frame,a.solver_precision)
