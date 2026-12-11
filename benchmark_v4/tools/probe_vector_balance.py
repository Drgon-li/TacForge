"""Compare MJWarp solve stages at an archived Universa80 state."""

import argparse
from dataclasses import fields
from pathlib import Path
import json
from time import monotonic

import numpy as np

from benchmark_v4.data.io import file_hash, publish_json
from benchmark_v4.data.protocols import Case
from benchmark_v4.paths import configure_isaac, owned_output


SOLVER_SHA256 = 'bba0c67182ade84f5375d6a066048e111edd3371b33d46a6f1246349f22bb30a'


def load_frame(raw, time_s):
    manifest = json.loads((raw / 'hashes.json').read_text())['files']
    names = ('config.json', 'native/state.npz')
    for name in names:
        if file_hash(raw / name) != manifest[name]:
            raise ValueError(f'Source hash mismatch: {name}')
    config = json.loads((raw / names[0]).read_text())
    with np.load(raw / names[1], allow_pickle=False) as states:
        i = int(np.argmin(abs(states['time_s'] - time_s)))
        if i == 0 or abs(states['time_s'][i] - time_s) > 1e-9:
            raise ValueError('Time must identify an archived noninitial sample')
        frame = {name: states[name][i] for name in (
            'time_s', 'full_qpos', 'full_qvel', 'qfrc_applied', 'qfrc_constraint',
            'qacc', 'dynamics_residual', 'solver_niter')}
        # Historical raw samples do not carry the preceding physics step's
        # warm-start state. Reuse the preceding sampled acceleration as a seed.
        frame['warm_seed'] = states['qacc'][i - 1]
    return config, frame, {name: manifest[name] for name in names}


def iteration_trace(module, mode):
    """Use the native iteration body and record its first stop decision."""
    wp = module.wp
    original = module._solve
    trace = []

    def solve(model, data, ctx):
        opt = model.opt
        cold = mode in ('cold','cold_continue_gradient')
        wp.copy(data.qacc, data.qacc_smooth if cold else data.qacc_warmstart)
        module.init_context(model, data, ctx, grad=True)
        wp.launch(module.solve_init_search, dim=(data.nworld, model.nv),
                  inputs=[ctx.Mgrad], outputs=[ctx.search, ctx.search_dot])
        costs = wp.empty((data.nworld, opt.ls_iterations if opt.ls_parallel else 0), dtype=float)
        active = wp.full(shape=(1,), value=data.nworld, dtype=int)
        scale = float(model.stat.meaninertia.numpy()[0]) * model.nv
        tol = float(opt.tolerance.numpy()[0])
        for _ in range(opt.iterations):
            before = data.qacc.numpy().copy()
            gradient = ctx.grad.numpy()[0, :model.nv].copy()
            direction = ctx.search.numpy()[0].copy()
            module._solver_iteration(model, data, ctx, costs, active)
            change = data.qacc.numpy()[0] - before[0]
            previous_cost = float(ctx.prev_cost.numpy()[0])
            cost = float(ctx.cost.numpy()[0])
            scaled_gradient = float(np.sqrt(ctx.grad_dot.numpy()[0]) / scale)
            scaled_improvement = (previous_cost - cost) / scale
            stopped = not int(active.numpy()[0])
            trace.append(dict(
                previous_cost=previous_cost, cost=cost, tolerance=tol,
                scaled_improvement=scaled_improvement, scaled_gradient=scaled_gradient,
                objective_stop=scaled_improvement < tol, gradient_stop=scaled_gradient < tol,
                search_directional_derivative=float(gradient @ direction),
                max_acceleration_change=float(np.max(np.abs(change))), native_stop=stopped,
            ))
            if stopped:
                # Diagnostic only: give the unchanged line search a chance to
                # proceed when the objective plateaued above gradient tolerance.
                if mode not in ('continue_gradient','cold_continue_gradient') or scaled_gradient < tol or not change.any():
                    break
                ctx.done.zero_()
                active.fill_(1)
    module._solve = solve
    return trace, original


def extract_step(solver, dt, vid, before, after):
    data = solver.mjw_data
    field = {name: getattr(data, name).numpy()[0].astype(float) for name in (
        'qacc', 'qfrc_smooth', 'qfrc_constraint', 'qfrc_applied')}
    mass = data.qM.numpy()[0].astype(float)
    if mass.ndim != 2 or mass.shape != (solver.mj_model.nv, solver.mj_model.nv):
        import mujoco
        dense = np.empty((solver.mj_model.nv, solver.mj_model.nv))
        mujoco.mj_fullM(solver.mj_model, dense, mass.reshape(-1))
        mass = dense
    native = field['qfrc_constraint'][vid]
    reference = (mass @ field['qacc'] - field['qfrc_smooth'])[vid]
    integrated = (mass @ ((after - before) / dt) - field['qfrc_smooth'])[vid]
    limit = np.maximum(1e-5, .01 * np.abs(reference))
    return dict(constraint_N=native[:3].tolist(), acceleration_reference_N=reference[:3].tolist(),
                solve_residual_N=(reference - native)[:3].tolist(),
                integrated_residual_N=(integrated - native)[:3].tolist(), limit_N=limit[:3].tolist(),
                passed=(np.abs(reference - native) <= limit)[:3].tolist(),
                yaw_residual_Nm=float((reference - native)[3]),
                solver_iterations=int(data.solver_niter.numpy()[0]),
                contacts=int(data.nacon.numpy()[0]))


def prepare_fixture(config, output, device, share_gpu):
    method = config['sensor']['method']
    if method not in ('rigid', 'spring_balls', 'hydroelastic'):
        raise ValueError('Only the three MJWarp-backed methods use this solver')
    case = Case(**{f.name: config['scenario'][f.name] for f in fields(Case)
                   if f.name in config['scenario']})
    project = configure_isaac(f'isaac_{method}')
    if device != 'cpu':
        from benchmark_v4.run import require_idle_gpu
        require_idle_gpu(allow_shared=share_gpu)
    if case.epa_contact_fix:
        from benchmark_v4.physics.contact_compat import install
        install(output.parent / 'probe_vector_balance_epa')
    from benchmark_v4.physics.isaac_fixture import build
    from mujoco_warp._src import solver as mjw_solver

    source_hash = file_hash(Path(mjw_solver.__file__))
    if source_hash != SOLVER_SHA256:
        raise RuntimeError(f'Unverified MJWarp iteration source: {source_hash}')
    return case, build(case, project, method, sensor_config=config['sensor'], device=device), mjw_solver


def probe(raw, time_s, output, device, share_gpu=False):
    config, frame, source_hashes = load_frame(raw, time_s)
    case, fixture, mjw_solver = prepare_fixture(config, output, device, share_gpu)
    model, solver, pipe, contacts, s0, s1, ctl, _ = fixture
    import warp as wp
    import newton
    options = solver.mjw_model.opt
    vid = np.asarray(config['force_balance_rows'])
    force = np.zeros(model.joint_dof_count, dtype=np.float32)
    force[vid] = frame['qfrc_applied']
    q = frame['full_qpos'].astype(np.float32)
    v = frame['full_qvel'].astype(np.float32)
    default_parallel = options.ls_parallel
    result = {}
    default_tolerance = float(options.tolerance.numpy()[0])
    requested = float(solver.mj_model.opt.tolerance)
    for mode in ('stock', 'trace', 'archive_acceleration_seed', 'cold', 'parallel',
                 'continue_gradient', 'requested_tolerance'):
        with wp.ScopedDevice(device):
            s0.joint_q.assign(q)
            s0.joint_qd.assign(v)
            newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
            s0.clear_forces()
            ctl.joint_f.assign(force)
            seed = frame['qacc'] if mode == 'archive_acceleration_seed' else frame['warm_seed']
            solver.mjw_data.qacc_warmstart.assign(seed[None].astype(np.float32))
            if case.collision_source == 'newton':
                pipe.collide(s0, contacts)
            options.ls_parallel = True if mode == 'parallel' else default_parallel
            options.tolerance.fill_(requested if mode == 'requested_tolerance' else default_tolerance)
            trace, original = ([], mjw_solver._solve) if mode == 'stock' else iteration_trace(mjw_solver, mode)
            try:
                solver.step(s0, s1, ctl, contacts, case.dt_s)
                result[mode] = extract_step(solver, case.dt_s, vid, v.astype(float),
                                            s1.joint_qd.numpy().astype(float))
                result[mode]['iterations'] = trace
            finally:
                mjw_solver._solve = original
                options.ls_parallel = default_parallel
                options.tolerance.fill_(default_tolerance)
    return dict(
        method=config['sensor']['method'], device=device, raw_uuid=config['uuid'], raw_hashes=source_hashes,
        mjwarp_solver_sha256=SOLVER_SHA256, dt_s=case.dt_s, time_s=float(frame['time_s']),
        seed='preceding 100 Hz archived acceleration; archive_acceleration_seed uses the selected '
             'frame result as an alternative test input; true previous-step warm start was not saved',
        original_residual_N=frame['dynamics_residual'][:3].tolist(),
        original_contact_N=frame['qfrc_constraint'][:3].tolist(),
        original_solver_iterations=int(frame['solver_niter']), variants=result,
        requested_solver_tolerance=requested, effective_stock_tolerance=default_tolerance,
    )


def episode(raw, output, device, mode, share_gpu=False):
    from benchmark_v4.data.protocols import drive, timing
    config, _, source_hashes = load_frame(raw, .01)
    method = config['sensor']['method']
    case, fixture, _ = prepare_fixture(config, output, device, share_gpu)
    if any(case.uv_m) or case.task not in ('B1', 'D1'):
        raise ValueError('Full-trace replay currently supports centered B1/D1 anchors')
    from mujoco_warp._src.types import DisableBit
    from isaac_tacforge.backends.rigid import solved_contacts

    model, solver, pipe, contacts, s0, s1, ctl, _ = fixture
    if mode == 'cold':
        solver.mjw_model.opt.disableflags |= DisableBit.WARMSTART
    if mode == 'requested_tolerance':
        solver.mjw_model.opt.tolerance.fill_(solver.mj_model.opt.tolerance)
    vid = np.asarray(config['force_balance_rows'])
    mj = solver.mj_model
    jids = mj.dof_jntid[vid]
    limited = mj.jnt_limited[jids].astype(bool)
    bounds = mj.jnt_range[jids][limited]
    if mj.neq or mj.dof_frictionloss[vid].any():
        raise ValueError('Tool constraint terms cannot be isolated')
    dt = case.dt_s
    steps = round(case.duration_s / dt)
    stride = round(.005 / dt)
    release = None
    output.mkdir(parents=True, exist_ok=True)
    timers = timing(case)
    started = monotonic()
    force = np.zeros(model.joint_dof_count, dtype=np.float32)
    rows = []
    for step in range(steps):
        t = step * dt
        q = s0.joint_q.numpy()[vid].astype(float)
        v = s0.joint_qd.numpy().astype(float)
        if not np.isfinite(q).all() or not np.isfinite(v).all():
            raise ValueError(f'Nonfinite state at step {step}')
        if t >= timers['unload_start_s'] and release is None:
            release = q.copy()
        force[vid] = drive(case, t, q, v[vid], release)['total']
        ctl.joint_f.assign(force)
        s0.clear_forces()
        if case.collision_source == 'newton':
            pipe.collide(s0, contacts)
            if int(contacts.rigid_contact_count.numpy()[0]) > contacts.rigid_contact_max:
                raise RuntimeError('Newton contact capacity exceeded')
        solver.step(s0, s1, ctl, contacts, dt)
        if step % stride == 0:
            if (np.any(q[limited] <= bounds[:,0] + .01)
                    or np.any(q[limited] >= bounds[:,1] - .01)):
                raise ValueError(f'Tool approached a joint stop at step {step}')
            data = extract_step(solver, dt, vid, v, s1.joint_qd.numpy().astype(float))
            total = np.zeros(3)
            for _, _, _, f, *_ in solved_contacts(solver, np.zeros(3), np.eye(3)):
                total += f
            rows.append(dict(t=t, q=q.tolist(), v=v[vid].tolist(), native_sensor_N=total.tolist(), **data))
        s0, s1 = s1, s0
        if step % round(.25 / dt) == 0:
            print(f'{method} {mode} t={t:.2f} s, {monotonic()-started:.1f} s elapsed', flush=True)
    series = {name: np.asarray([row[name] for row in rows]) for name in rows[0]}
    if not all(np.isfinite(values).all() for values in series.values()):
        raise ValueError('Nonfinite sampled output')
    if series['contacts'].max() > solver.mjw_data.naconmax:
        raise RuntimeError('MJWarp contact capacity exceeded')
    np.savez_compressed(output / 'trace.npz', **series)
    err = series['acceleration_reference_N'] + series['native_sensor_N']
    bad = abs(err) > series['limit_N']
    return dict(
        method=method, device=device, mode=mode, raw_uuid=config['uuid'], raw_hashes=source_hashes,
        mjwarp_solver_sha256=SOLVER_SHA256, tool_other_constraints_excluded=True,
        tolerance=float(solver.mjw_model.opt.tolerance.numpy()[0]), dt_s=dt, steps=steps,
        wall_s=monotonic()-started, samples=len(rows),
        fail_per_axis=bad.sum(0).tolist(), max_error_N=np.max(abs(err),axis=0).tolist(),
        max_native_constraint_difference_N=np.max(
            abs(series['constraint_N']+series['native_sensor_N']), axis=0).tolist(),
        max_integrated_residual_N=np.max(abs(series['integrated_residual_N']),axis=0).tolist(),
        tail_max_abs_force_N=np.max(abs(series['native_sensor_N'][series['t']>=timers['release_check_s']]),
                                    axis=0).tolist(),
        per_axis_motion_range=np.ptp(series['q'], axis=0).tolist(),
        max_solver_iterations=int(series['solver_iterations'].max()),
        trace_sha256=file_hash(output / 'trace.npz'),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--time-s', type=float)
    mode.add_argument('--full', choices=('stock', 'cold', 'requested_tolerance'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), default='cuda:0')
    parser.add_argument('--share-gpu', action='store_true',
                        help='Requires explicit authorization and at least 8 GiB free')
    args = parser.parse_args()
    output = owned_output(args.output)
    if args.full is not None:
        result = episode(args.raw, output, args.device, args.full, args.share_gpu)
        publish_json(output / 'episode.json', result)
        print(json.dumps(result, indent=2), flush=True)
        return
    result = probe(args.raw, args.time_s, output, args.device, args.share_gpu)
    publish_json(output / 'frozen_step.json', result)
    for name, row in result['variants'].items():
        print(name, row['contacts'], row['solver_iterations'], row['solve_residual_N'], flush=True)


if __name__ == '__main__':
    main()
