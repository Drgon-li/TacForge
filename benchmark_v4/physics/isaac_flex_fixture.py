"""Owned Stage-1 canonical fixture. Copied stable builder; zero gravity, explicit geometry,
four independent force-driven DOFs. Inherited solver/material modules are source-hashed.
No source-file mutation and no prescribed body-pose writes during stepping.
"""
import importlib
import numpy as np
from scipy.spatial.transform import Rotation
from isaac_tacforge.backends.rigid import vendor, attach_discrete
from isaac_tacforge.geometry import volume

def build(plan, device, *, sensor_attachment=None):
    import newton
    import warp as wp
    from newton._src.geometry.flags import ShapeFlags
    cfg, p = (plan['sensor'], plan['protocol'])
    wp.init()
    with wp.ScopedDevice(device):
        base = vendor()
        from isaac_tacforge.backends.flex_material import configure
        configure(base, cfg)
        sensor = importlib.import_module('sensor')
        contact = importlib.import_module('contact')
        size = np.asarray(cfg['layout']['size_uvn_m'])
        uv = np.asarray(cfg['layout']['uv_m'])
        b = newton.ModelBuilder(gravity=0.0)
        sensor.SIZE[:] = size
        sensor.SPEC = cfg
        sensor.layout = lambda: uv.copy()
        bottom = np.array([0.0, 0.0, -size[2]])
        basis = np.eye(3)
        host = b.add_link(label='standalone_sensor_host')
        fixed = b.add_joint_fixed(-1, host, label='standalone_host_fixed')
        b.add_articulation([fixed], label='standalone_host')
        poses = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
        base.frames = lambda q, ids: [(bottom, basis)]
        base.mounting_report = lambda: {'profile': 'standalone-flat-host', 'hard_pin': False, 'finite_bonds': True}
        if sensor_attachment is None:
            info = base.attach_pads(b, [host], poses)
        else:
            info = sensor_attachment(b, [host], poses, cfg, base)
        links = [host]
        runtime_overrides = ['SIZE', 'layout', 'sensor_spec', 'standalone host frames']
        surface = bottom + basis[:, 2] * size[2]
        from isaac_tacforge.geometry import parts, volume, lower_z
        shape_parts = p['geometry_parts']
        origin = surface + basis @ np.array([*p['offset_uv_m'], p['initial_gap_m'] - -p['half_height_m']])
        frame_rotation = Rotation.from_matrix(basis)
        shape_parts = [dict(part, position=frame_rotation.apply(part['position']).tolist(), quat_xyzw=(frame_rotation * Rotation.from_quat(part.get('quat_xyzw', [0.0, 0.0, 0.0, 1.0]))).as_quat().tolist()) for part in shape_parts]
        body = b.add_link(label='indenter')
        j = b.add_joint_d6(-1, body, parent_xform=wp.transform(origin, wp.quat_identity()), linear_axes=[newton.ModelBuilder.JointDofConfig(axis=tuple(axis), target_ke=0.0, target_kd=0.0, limit_lower=-1.0, limit_upper=1.0, effort_limit=1000.0) for axis in np.eye(3)], angular_axes=[newton.ModelBuilder.JointDofConfig(axis=(0, 0, 1), target_ke=0.0, target_kd=0.0, limit_lower=-100.0, limit_upper=100.0, effort_limit=1.0)], label='indenter_guide')
        b.add_articulation([j], label='indenter_articulation')
        rho = p['indenter_mass_kg'] / sum((volume(v) for v in shape_parts))
        sc = newton.ModelBuilder.ShapeConfig(mu=0.5, density=float(rho), margin=1e-05, has_particle_collision=False)
        for k, part in enumerate(shape_parts):
            xf = wp.transform(part['position'], wp.quat(*part.get('quat_xyzw', [0, 0, 0, 1])))
            typ = part['type']
            if typ == 'box':
                b.add_shape_box(body, xform=xf, hx=part['half'][0], hy=part['half'][1], hz=part['half'][2], cfg=sc, label=f'target_{k}')
            elif typ == 'sphere':
                b.add_shape_sphere(body, xform=xf, radius=part['radius'], cfg=sc, label=f'target_{k}')
            elif typ == 'cylinder':
                b.add_shape_cylinder(body, xform=xf, radius=part['radius'], half_height=part['half_height'], cfg=sc, label=f'target_{k}')
            else:
                b.add_shape_mesh(body, xform=xf, mesh=newton.Mesh(part['vertices'], part['triangles']), cfg=sc, label=f'target_{k}')
        b.color()
        m = b.finalize(device=device)
        newton.eval_fk(m, m.joint_q, m.joint_qd, m)
        flags = m.shape_flags.numpy()
        flags &= ~int(ShapeFlags.COLLIDE_PARTICLES | ShapeFlags.COLLIDE_SHAPES)
        m.shape_flags.assign(flags)
        pipe = newton.CollisionPipeline(m, shape_pairs_filtered=wp.zeros(0, dtype=wp.vec2i, device=m.device), rigid_contact_max=64, soft_contact_max=1)
        pipe.soft_rigid_contact_pairs = wp.zeros(0, dtype=wp.vec2i, device=m.device)
        pipe._soft_rigid_contact_pair_count = 0
        solver = base.GripperVBD(m, info, rigid_tail_iterations=cfg['solver']['rigid_tail_iterations'], iterations=cfg['solver']['iterations'], particle_enable_self_contact=False, particle_enable_tile_solve=device != 'cpu', rigid_contact_hard=False, rigid_contact_history=False, friction_epsilon=0.0001, rigid_avbd_joint_alpha=0.0, rigid_body_contact_buffer_size=64)
        from isaac_tacforge.backends.area_shapes import CompoundAreaContact
        ac = CompoundAreaContact(m, info, body, shape_parts, k=cfg['contact']['k_area_n_m3'], c=cfg['contact']['c_area_ns_m3'], eps=cfg['contact']['friction_epsilon_m_s'])
        ac.loads = wp.zeros((len(links), len(uv)), dtype=float, device=m.device)
        ac.pad_force = wp.zeros(len(links), dtype=wp.vec3, device=m.device)
        solver.stiffness.assign(np.asarray(info['areas']) * cfg['mounting']['k_area_n_m3'])
        solver.area_contact = ac
        s0, s1 = (m.state(), m.state())
        newton.eval_fk(m, m.joint_q, m.joint_qd, s0)
        newton.eval_fk(m, m.joint_q, m.joint_qd, s1)
        info.update(indenter_body=body, guide_q_index=int(m.joint_q_start.numpy()[j]), guide_v_index=int(m.joint_qd_start.numpy()[j]), initial_center=origin, surface_origin_initial_m=surface, basis_initial=basis, runtime_layout_overrides=runtime_overrides, shape_parts=shape_parts)
        if p.get('capture_solver_step', False):
            from isaac_tacforge.backends.gpu_step import install_exact_step
            info['exact_step_capture'] = install_exact_step(solver)
        return (m, pipe, solver, s0, s1, m.control(), info)
