"""Owned Stage-1 canonical fixture. Copied stable builder; zero gravity, explicit geometry,
three finite driven translation DOFs. Inherited solver/material modules are source-hashed.
No source-file mutation and no prescribed body-pose writes during stepping.
"""
import importlib
import numpy as np
from scipy.spatial.transform import Rotation
from isaac_tacforge.backends.rigid import vendor, attach_discrete
from isaac_tacforge.geometry import volume

def build(plan, device, sensor_attachment=None):
    import newton
    import warp as wp
    from newton._src.geometry.flags import ShapeFlags
    cfg, p = (plan['sensor'], plan['protocol'])
    method = cfg['method']
    if method == 'hydroelastic' and device == 'cpu':
        raise NotImplementedError('Installed Newton CPU MuJoCo step ignores external contacts; hydroelastic requires admitted MJWarp GPU run')
    wp.init()
    with wp.ScopedDevice(device):
        b = newton.ModelBuilder(gravity=0.0)
        uv = np.asarray(cfg['layout']['uv_m'])
        size = np.asarray(cfg['layout']['size_uvn_m'])
        scene = []
        all_sensor = []
        joints = []
        ball_bodies = []
        robot_targets = None
        host = 0
        host = b.add_link(label='standalone_sensor_host')
        joints.append(b.add_joint_fixed(-1, host, label='standalone_host_fixed'))
        origin = np.zeros(3)
        basis = np.eye(3)
        localorigin = np.zeros(3)
        localbasis = np.eye(3)
        localquat = Rotation.from_matrix(localbasis).as_quat()
        attach = sensor_attachment or attach_discrete
        scene, all_sensor, sensor_joints, ball_bodies = attach(b, cfg, host, localorigin, localbasis)
        joints.extend(sensor_joints)
        if joints:
            b.add_articulation(joints, label='sensor_articulation')
        qrot = Rotation.from_matrix(basis).as_quat()
        indenter_origin = origin + basis @ np.array([*p['offset_uv_m'], p['initial_gap_m'] - -p['half_height_m']])
        body = b.add_link(label='indenter')
        j = b.add_joint_d6(-1, body, parent_xform=wp.transform(indenter_origin, wp.quat_identity()), linear_axes=[newton.ModelBuilder.JointDofConfig(axis=tuple(axis), target_ke=p['control_ke_n_m'], target_kd=p['control_kd_ns_m'], limit_lower=-0.01, limit_upper=0.01, effort_limit=p['control_force_limit_n']) for axis in np.eye(3)], label='indenter_guide')
        b.add_articulation([j], label='indenter_articulation')
        shape_parts = p['geometry_parts']
        rho = p['indenter_mass_kg'] / sum((volume(x) for x in shape_parts))
        target_cfg = newton.ModelBuilder.ShapeConfig(mu=cfg['contact']['mu'], ke=cfg['contact']['ke_n_m'], kd=cfg['contact']['kd_ns_m'], density=rho, margin=cfg['contact']['margin_m'], has_particle_collision=False)
        if method == 'rigid':
            target_cfg.gap = cfg['contact']['collision_gap_m']
        if method == 'hydroelastic':
            target_cfg.gap = cfg['hydroelastic']['collision_gap_m']
            target_cfg.is_hydroelastic = True
            target_cfg.kh = cfg['hydroelastic']['kh_n_m3']
            target_cfg.sdf_target_voxel_size = cfg['hydroelastic']['sdf_target_voxel_size_m']
            target_cfg.sdf_narrow_band_range = tuple(cfg['hydroelastic']['sdf_narrow_band_m'])
        for k, part in enumerate(shape_parts):
            transform = wp.transform(part['position'], wp.quat(*part.get('quat_xyzw', [0, 0, 0, 1])))
            typ = part['type']
            if typ == 'box':
                b.add_shape_box(body, xform=transform, hx=part['half'][0], hy=part['half'][1], hz=part['half'][2], cfg=target_cfg, label=f'target_{k}')
            elif typ == 'sphere':
                b.add_shape_sphere(body, xform=transform, radius=part['radius'], cfg=target_cfg, label=f'target_{k}')
            elif typ == 'cylinder':
                b.add_shape_cylinder(body, xform=transform, radius=part['radius'], half_height=part['half_height'], cfg=target_cfg, label=f'target_{k}')
            else:
                mesh = newton.Mesh(part['vertices'], part['triangles'])
                if method == 'hydroelastic':
                    mesh.build_sdf(target_voxel_size=cfg['hydroelastic']['sdf_target_voxel_size_m'], narrow_band_range=tuple(cfg['hydroelastic']['sdf_narrow_band_m']))
                import copy
                mesh_cfg = copy.copy(target_cfg)
                if method == 'hydroelastic':
                    mesh_cfg.sdf_target_voxel_size = None
                    mesh_cfg.sdf_narrow_band_range = (-0.1, 0.1)
                b.add_shape_mesh(body, xform=transform, mesh=mesh, cfg=mesh_cfg, label=f'target_{k}')
            scene.append(part | {'body': body, 'quat_xyzw': part.get('quat_xyzw', [0, 0, 0, 1]), 'role': 'indenter'})
        m = b.finalize(device=device)
        s0, s1 = (m.state(), m.state())
        control = m.control()
        if ball_bodies:
            inertia = m.body_inertia.numpy()
            inverse = m.body_inv_inertia.numpy()
            mass = m.body_mass.numpy()
            value = cfg['mechanics']['rotational_inertia_kg_m2']
            if value <= 0 or not np.allclose(mass[ball_bodies], cfg['mechanics']['mass_kg'], rtol=1e-06, atol=0):
                raise ValueError('Sphere mass/inertia mismatch')
            inertia_before = inertia[ball_bodies].copy()
            for bid in ball_bodies:
                inertia[bid] = np.eye(3) * value
                inverse[bid] = np.eye(3) / value
            m.body_inertia.assign(inertia)
            m.body_inv_inertia.assign(inverse)
        newton.eval_fk(m, m.joint_q, m.joint_qd, s0)
        pipe = None
        if method == 'hydroelastic':
            from newton.geometry import HydroelasticSDF
            pipe = newton.CollisionPipeline(m, rigid_contact_max=cfg['hydroelastic']['rigid_contact_max'], reduce_contacts=cfg['hydroelastic']['reduce_contacts'], sdf_hydroelastic_config=HydroelasticSDF.Config(output_contact_surface=True, reduce_contacts=cfg['hydroelastic']['reduce_contacts'], anchor_contact=cfg['hydroelastic'].get('anchor_contact', True), moment_matching=cfg['hydroelastic'].get('moment_matching', True), pre_prune_contacts=False, mc_edge_clamp_min=cfg['hydroelastic'].get('mc_edge_clamp_min', 0.02), buffer_fraction=cfg['hydroelastic']['buffer_fraction'], buffer_mult_iso=cfg['hydroelastic']['buffer_mult_iso'], buffer_mult_contact=cfg['hydroelastic']['buffer_mult_contact']))
        else:
            pipe = newton.CollisionPipeline(m, rigid_contact_max=max(1024, 8 * len(all_sensor)))
        contacts = pipe.contacts()
        capacity = cfg['hydroelastic']['rigid_contact_max'] if method == 'hydroelastic' else max(1024, 8 * len(all_sensor))
        solver = newton.solvers.SolverMuJoCo(m, use_mujoco_cpu=device == 'cpu', use_mujoco_contacts=device == 'cpu' or method == 'spring_balls', solver='newton', integrator='implicitfast', cone='elliptic', iterations=cfg['solver']['iterations'], tolerance=cfg['solver'].get('tolerance', 1e-08), ls_tolerance=cfg['solver'].get('ls_tolerance', 0.01), nconmax=capacity, njmax=4 * capacity, skip_visual_only_geoms=False, impratio=cfg['solver']['impratio'])
        if method == 'hydroelastic':
            from isaac_tacforge.backends.hydro_units import install
            install(solver, contacts, cfg['hydroelastic']['effective_pressure_viscosity_n_s_m3'] / (cfg['hydroelastic']['kh_n_m3'] * 0.5), dt_s=cfg['solver']['dt_s'], tangent_law=cfg['hydroelastic'].get('tangent_law', 'legacy'))
        info = {'element_count': len(all_sensor), 'host_body': host, 'indenter_body': body, 'guide_q_index': int(m.joint_q_start.numpy()[j]), 'sensor_origin_local_m': localorigin, 'sensor_basis_local': localbasis, 'scene': scene, 'shape_ids': all_sensor, 'body_labels': m.body_label, 'shape_labels': m.shape_label, 'robot_targets': robot_targets}
        info['effective_properties'] = {'geom_margin_m': solver.mj_model.geom_margin.tolist(), 'body_mass_kg': solver.mj_model.body_mass.tolist(), 'body_principal_inertia_kg_m2': solver.mj_model.body_inertia.tolist(), 'joint_armature': solver.mj_model.dof_armature.tolist(), 'actuator_gain': solver.mj_model.actuator_gainprm[:, 0].tolist(), 'actuator_bias': solver.mj_model.actuator_biasprm[:, :3].tolist(), 'robot_damping_conversion': 'effective 500; absolute in SolverMuJoCo, relative .01 in VBD 1.2', 'sphere_tensor_restored_before_solver': bool(ball_bodies), 'sphere_inertia_before_restore': inertia_before.tolist() if ball_bodies else None, 'hydro_unit_adapter': getattr(solver, 'hydro_unit_adapter', None)}
        if device != 'cpu' and plan['protocol'].get('capture_solver_step'):
            from isaac_tacforge.backends.gpu_step import install_exact_step, install_exact_collision
            info['step_execution'] = install_exact_step(solver)
            if plan['protocol'].get('capture_collision') and cfg['method'] == 'hydroelastic':
                install_exact_collision(pipe)
        return (m, solver, pipe, contacts, s0, s1, control, info)
