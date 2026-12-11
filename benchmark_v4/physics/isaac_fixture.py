"""Four-DOF rigid fixture on unchanged accepted Newton sensor/contact configuration.

Builder extraction follows revision_r2/isaac_discrete.py; target servo is explicit
joint_f PD so release cannot leave a hidden position actuator active.
"""
import sys
from pathlib import Path
import numpy as np

def build(s, project, method='rigid', solver_tolerance=None, jacobian=None, *,
          sensor_config=None, device='cuda:0', native_cpu=False):
    frozen = Path(project) / 'runtime'
    sys.path.insert(0, str(frozen))
    import warp as wp, newton
    from isaac_tacforge.config import digest
    from benchmark_v4.physics.isaac import geometry
    from benchmark_v4.data.pilot import half_height
    if sensor_config is None:
        raise ValueError('This fixture requires a Universa80 sensor configuration')
    from copy import deepcopy
    cfg = deepcopy(sensor_config)
    if cfg['method'] != method or cfg['solver']['dt_s'] != s.dt_s:
        raise ValueError('Replay sensor does not match the fixture method or time step')
    if cfg['layout']['name'] != 'universa80':
        raise ValueError('This replay entry accepts only the Universa80 asset')
    from benchmark_v4.physics.universa import attach_discrete
    if solver_tolerance is not None:
        cfg['solver']['tolerance'] = solver_tolerance
    cfg.pop('sensor_config_hash', None)
    cfg['sensor_config_hash'] = digest(cfg)
    wp.init()
    wp.set_device(device)
    b = newton.ModelBuilder(gravity=0.0)
    host = b.add_link(label='standalone_sensor_host')
    fixed = b.add_joint_fixed(-1, host)
    scene, shapes, joints, balls = attach_discrete(b, cfg, host, np.zeros(3), np.eye(3))
    b.add_articulation([fixed] + joints, label='sensor_articulation')
    body = b.add_link(label='indenter')
    initial = np.array([0.0, 0.0, half_height(s) + 0.0004])
    j = b.add_joint_d6(-1, body, parent_xform=wp.transform(initial, wp.quat_identity()), linear_axes=[newton.ModelBuilder.JointDofConfig(axis=tuple(axis), target_ke=0.0, target_kd=0.0, limit_lower=-1.0, limit_upper=1.0, effort_limit=1000.0) for axis in np.eye(3)], angular_axes=[newton.ModelBuilder.JointDofConfig(axis=(0.0, 0.0, 1.0), target_ke=0.0, target_kd=0.0, limit_lower=-100.0, limit_upper=100.0, effort_limit=1.0)], label='indenter_guide')
    b.add_articulation([j], label='indenter_articulation')
    from isaac_tacforge.geometry import volume
    parts = geometry(s)
    density = 0.05 / sum((volume(p) for p in parts))
    c = cfg['contact']
    sc = newton.ModelBuilder.ShapeConfig(mu=c['mu'], ke=c['ke_n_m'], kd=c['kd_ns_m'], density=density, margin=c['margin_m'], gap=c.get('collision_gap_m', 0.0), has_particle_collision=False)
    if method == 'hydroelastic':
        h = cfg['hydroelastic']
        sc.gap = h['collision_gap_m']
        sc.is_hydroelastic = True
        sc.kh = h['kh_n_m3']
        sc.sdf_target_voxel_size = h['sdf_target_voxel_size_m']
        sc.sdf_narrow_band_range = tuple(h['sdf_narrow_band_m'])
    for i, p in enumerate(parts):
        xf = wp.transform(p['position'], wp.quat(*p.get('quat_xyzw', [0, 0, 0, 1])))
        if p['type'] == 'sphere':
            b.add_shape_sphere(body, xform=xf, radius=p['radius'], cfg=sc, label=f'target_{i}')
        else:
            b.add_shape_box(body, xform=xf, hx=p['half'][0], hy=p['half'][1], hz=p['half'][2], cfg=sc, label=f'target_{i}')
    m = b.finalize(device=device)
    if balls:
        inertia = m.body_inertia.numpy()
        inverse = m.body_inv_inertia.numpy()
        mass = m.body_mass.numpy()
        value = cfg['mechanics']['rotational_inertia_kg_m2']
        assert value > 0 and np.allclose(mass[balls], cfg['mechanics']['mass_kg'], rtol=1e-06, atol=0)
        for bid in balls:
            inertia[bid] = np.eye(3) * value
            inverse[bid] = np.eye(3) / value
        m.body_inertia.assign(inertia)
        m.body_inv_inertia.assign(inverse)
    s0 = m.state()
    s1 = m.state()
    ctl = m.control()
    newton.eval_fk(m, m.joint_q, m.joint_qd, s0)
    capacity = 32768 if method == 'hydroelastic' else 1024
    if method == 'hydroelastic':
        from newton.geometry import HydroelasticSDF
        h = cfg['hydroelastic']
        pipe = newton.CollisionPipeline(m, rigid_contact_max=capacity, reduce_contacts=False, sdf_hydroelastic_config=HydroelasticSDF.Config(output_contact_surface=True, reduce_contacts=False, anchor_contact=False, moment_matching=False, pre_prune_contacts=False, mc_edge_clamp_min=h.get('mc_edge_clamp_min', 0.02), buffer_fraction=h['buffer_fraction'], buffer_mult_iso=h['buffer_mult_iso'], buffer_mult_contact=h['buffer_mult_contact']))
    else:
        pipe = newton.CollisionPipeline(m, rigid_contact_max=capacity)
    contacts = pipe.contacts()
    if native_cpu and (device != 'cpu' or method == 'hydroelastic'):
        raise ValueError('Native CPU fixture requires a CPU device and discrete contacts')
    solver = newton.solvers.SolverMuJoCo(m, use_mujoco_cpu=native_cpu, use_mujoco_contacts=native_cpu or s.collision_source == 'mjwarp', solver='newton', integrator='implicitfast', cone='elliptic', jacobian=jacobian, iterations=cfg['solver']['iterations'], tolerance=cfg['solver'].get('tolerance', 1e-08), ls_tolerance=cfg['solver'].get('ls_tolerance', 0.01), nconmax=capacity, njmax=4 * capacity, skip_visual_only_geoms=False, impratio=cfg['solver']['impratio'])
    if solver_tolerance is not None:
        # This installed MJWarp converter clamps the host tolerance to 1e-6.
        # Only the explicit V4.1 option overrides it; historical paths stay intact.
        requested = float(solver_tolerance)
        if not np.isfinite(requested) or requested <= 0:
            raise ValueError('Solver tolerance must be positive and finite')
        if not native_cpu:
            solver.mjw_model.opt.tolerance.fill_(requested)
            effective = solver.mjw_model.opt.tolerance.numpy()
        else:
            effective = np.asarray(solver.mj_model.opt.tolerance)
        if not np.allclose(effective, requested, rtol=1e-6, atol=0):
            raise RuntimeError(f'Solver tolerance propagation failed: {effective} != {requested}')
    if s.contact_profile == 'smooth10um':
        solver.mj_model.geom_solimp[:] = cfg['contact']['solimp']
        if not native_cpu:
            values = solver.mjw_model.geom_solimp.numpy()
            values[:] = cfg['contact']['solimp']
            solver.mjw_model.geom_solimp.assign(values)
    if method == 'hydroelastic':
        from isaac_tacforge.backends.hydro_units import install
        h = cfg['hydroelastic']
        install(solver, contacts, h['effective_pressure_viscosity_n_s_m3'] / (h['kh_n_m3'] * 0.5), dt_s=s.dt_s, tangent_law=h.get('tangent_law', 'legacy'))
    qstart = int(m.joint_q_start.numpy()[j])
    vstart = int(m.joint_qd_start.numpy()[j])
    assert solver.mj_model.nv == m.joint_dof_count
    return (m, solver, pipe, contacts, s0, s1, ctl, dict(sensor=cfg, body=body, host=host, initial_center=initial.tolist(), frozen=str(frozen), scene=scene, shape_ids=shapes, ball_bodies=balls, qstart=qstart, vstart=vstart))
