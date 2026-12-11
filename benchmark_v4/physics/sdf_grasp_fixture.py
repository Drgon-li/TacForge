"""Free-sphere lift on Universa80 pads using the Isaac environment's Newton CPU or GPU backend."""

import argparse
import importlib.metadata
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_v4.data.io import file_hash, publish_json
from benchmark_v4.data.pilot import smooth
from benchmark_v4.data.provenance import uuid7
from benchmark_v4.paths import configure_isaac, owned_output
from benchmark_v4.physics.grasp_protocol import RELEASES
from benchmark_v4.physics.universa import attach_discrete, flat_case, plan


DT = 1e-4
HZ = 200
RADIUS = .008
GRAVITY = 9.81
HOLD = (1.2, 1.95)
END = 2.8
BASES = np.array([[[0, 0, 1], [1, 0, 0], [0, 1, 0]],
                  [[0, 0, -1], [-1, 0, 0], [0, 1, 0]]], float)


def capture(mass, out, sensor_profile=None, torque_peak_Nm=0., *, method='spring_balls',
            native_export=False, share_gpu=False, steps=None, release='air_release',
            record_grasp_reference=False, hydro_impratio=None, clamp_peak_N=.48):
    import mujoco
    import newton
    import warp as wp
    from isaac_tacforge.backends.contact_readback import read_contacts

    started = perf_counter()
    if not np.isfinite(torque_peak_Nm) or not 0 <= torque_peak_Nm <= .002:
        raise ValueError('This bounded grasp test accepts 0 to 2 mN m external torque')
    if method not in ('rigid', 'spring_balls', 'hydroelastic'):
        raise ValueError('Unsupported Newton grasp method')
    if record_grasp_reference and (method!='spring_balls' or not native_export):
        raise ValueError('Grasp reference requires Newton CPU spring balls with native export')
    hydro = method == 'hydroelastic'
    if not np.isfinite(clamp_peak_N) or clamp_peak_N<=0.:
        raise ValueError('Clamp amplitude must be finite and positive')
    if hydro_impratio is not None and (not hydro or not np.isfinite(hydro_impratio) or hydro_impratio<=0.):
        raise ValueError('A positive finite impedance ratio can only be set for hydroelastic grasp')
    release_plan = RELEASES[release]
    dt = .00005 if hydro else DT
    device = 'cuda:0' if hydro else 'cpu'
    if hydro:
        from benchmark_v4.run import require_idle_gpu
        require_idle_gpu(allow_shared=share_gpu)
        if not native_export or torque_peak_Nm:
            raise ValueError('Hydroelastic grasp uses the native export with no added external torque')
        wp.set_device(device)
    cfg = plan(method, flat_case())['sensor']
    if sensor_profile is not None:
        from benchmark_v4.physics.friction_profiles import spring_sensor
        cfg=spring_sensor(cfg,sensor_profile)
    b = newton.ModelBuilder(gravity=-GRAVITY)
    carriage = b.add_link(label='lift_carriage', mass=.10, inertia=wp.mat33(np.eye(3)*.001))
    lift = b.add_joint_prismatic(-1, carriage, axis=(0, 0, 1), target_ke=5000.,
                                 target_kd=85., label='lift')
    joints, hosts, jaws, shapes, balls = [lift], [], [], [], []
    origin_x = RADIUS + .00075
    for index, sign in enumerate((-1, 1)):
        jaw = b.add_link(label=f'jaw_{index}', mass=.03, inertia=wp.mat33(np.eye(3)*.001))
        center = (sign*origin_x, 0., RADIUS)
        joint = b.add_joint_prismatic(carriage, jaw, parent_xform=wp.transform(center, wp.quat_identity()),
                                      axis=tuple(BASES[index,:,2]), label=f'closure_{index}')
        _, jaw_shapes, sliders, jaw_balls = attach_discrete(b, cfg, jaw, np.zeros(3), BASES[index])
        joints.extend([joint, *sliders])
        hosts.append(jaw)
        jaws.append(joint)
        shapes.append(jaw_shapes)
        balls.append(jaw_balls)
    b.add_articulation(joints, label='gripper')
    obj = b.add_link(xform=wp.transform((0.,0.,RADIUS+.00005),wp.quat_identity()),label='free_sphere')
    obj_joint = b.add_joint_free(obj)
    b.add_articulation([obj_joint], label='sphere')
    values = cfg['contact']
    shape_properties = newton.ModelBuilder.ShapeConfig(
        mu=values['mu'], ke=values['ke_n_m'], kd=values['kd_ns_m'],
        density=mass/(4*np.pi*RADIUS**3/3), margin=values['margin_m'], gap=0.)
    if hydro:
        from copy import deepcopy
        h = cfg['hydroelastic']
        floor_properties = deepcopy(shape_properties)
        shape_properties.is_hydroelastic = True
        shape_properties.kh = h['kh_n_m3']
        shape_properties.gap = h['collision_gap_m']
        shape_properties.sdf_target_voxel_size = h['sdf_target_voxel_size_m']
        shape_properties.sdf_narrow_band_range = tuple(h['sdf_narrow_band_m'])
    else:
        floor_properties = shape_properties
    obj_shape = b.add_shape_sphere(obj, radius=RADIUS, cfg=shape_properties, label='target_sphere')
    floor = b.add_shape_box(-1, xform=wp.transform((0.,0.,-.005),wp.quat_identity()),
                            hx=.06, hy=.06, hz=.005, cfg=floor_properties, label='support_floor')
    for shape in sum(shapes, []):
        b.add_shape_collision_filter_pair(floor, shape)
    if hydro:
        for left in shapes[0]:
            for right in shapes[1]:
                b.add_shape_collision_filter_pair(left, right)
    model = b.finalize(device=device)
    inertia, inverse = model.body_inertia.numpy(), model.body_inv_inertia.numpy()
    if method == 'spring_balls':
        authored = cfg['mechanics']['rotational_inertia_kg_m2']
        for bid in sum(balls, []):
            inertia[bid], inverse[bid] = np.eye(3)*authored, np.eye(3)/authored
    inertia[obj], inverse[obj] = np.eye(3)*(.4*mass*RADIUS**2), np.eye(3)/(.4*mass*RADIUS**2)
    model.body_inertia.assign(inertia)
    model.body_inv_inertia.assign(inverse)
    before, after, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, before)
    capacity = 32768 if hydro else 1024
    options = {}
    if hydro:
        from newton.geometry import HydroelasticSDF
        options = dict(reduce_contacts=False, sdf_hydroelastic_config=HydroelasticSDF.Config(
            output_contact_surface=True, reduce_contacts=False, anchor_contact=False,
            moment_matching=False, pre_prune_contacts=False, mc_edge_clamp_min=h.get('mc_edge_clamp_min', .02),
            buffer_fraction=h['buffer_fraction'], buffer_mult_iso=h['buffer_mult_iso'],
            buffer_mult_contact=h['buffer_mult_contact']))
    pipe = newton.CollisionPipeline(model, rigid_contact_max=capacity, **options)
    contacts = pipe.contacts()
    impratio = cfg['solver']['impratio'] if hydro_impratio is None else hydro_impratio
    solver = newton.solvers.SolverMuJoCo(
        model, use_mujoco_cpu=not hydro, use_mujoco_contacts=not hydro, solver='newton',
        integrator='implicitfast', cone='elliptic', iterations=cfg['solver']['iterations'],
        tolerance=1e-12 if hydro else 1e-10, impratio=impratio,
        nconmax=capacity, njmax=4*capacity)
    if hydro:
        from isaac_tacforge.backends.hydro_units import install as install_units
        from benchmark_v4.physics.mjwarp_line_precision import install as install_precision
        from mujoco_warp._src.types import DisableBit
        solver.mjw_model.opt.disableflags |= DisableBit.WARMSTART
        solver.mjw_model.opt.tolerance.fill_(1e-12)
        install_units(solver, contacts, h['effective_pressure_viscosity_n_s_m3'] / (h['kh_n_m3']*.5),
                      dt_s=dt, tangent_law=h.get('tangent_law', 'legacy'))
        if hydro_impratio is not None:
            np.testing.assert_allclose(solver.mjw_model.opt.impratio_invsqrt.numpy(),1/np.sqrt(impratio),rtol=1e-6)
        precision_metadata, _ = install_precision(solver)
    else:
        solver.mj_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_WARMSTART)
    if solver.newton_shape_to_mjc_geom is None:
        solver._create_inverse_shape_mapping()
    mapping = solver.newton_shape_to_mjc_geom.numpy().reshape(-1)
    sensors = {int(mapping[s]): (side, -1 if hydro else k//(len(group)//80))
               for side, group in enumerate(shapes) for k, s in enumerate(group)}
    target, support = int(mapping[obj_shape]), int(mapping[floor])
    if min(*sensors, target, support) < 0 or not np.isclose(model.body_mass.numpy()[obj], mass):
        raise ValueError('Gripper/target MuJoCo geometry mapping or body mass invalid')
    # This fixture's floor supports the free ball and is outside the jaw
    # mechanism's collision domain. Native CPU collision uses MuJoCo masks.
    mj = solver.mj_model
    compiled_contact=None
    if sensor_profile is not None:
        expected=np.asarray(cfg['v41_profile']['expected_geom_solref'])
        actual=mj.geom_solref[[*sensors,target]]
        np.testing.assert_allclose(actual,np.broadcast_to(expected,actual.shape),atol=1e-10,rtol=1e-5)
        compiled_contact=np.unique(actual,axis=0).tolist()
    mj.geom_contype[list(sensors)], mj.geom_conaffinity[list(sensors)] = 1,2
    mj.geom_contype[target], mj.geom_conaffinity[target] = 2,5
    mj.geom_contype[support], mj.geom_conaffinity[support] = 4,2
    qstart = model.joint_q_start.numpy()
    vstart = model.joint_qd_start.numpy()
    closing = vstart[jaws]
    if record_grasp_reference:
        proxy_geometry = np.array([[int(mapping[shape]) for shape in group] for group in shapes])
        if proxy_geometry.shape!=(2,80) or np.shape(balls)!=(2,80):
            raise ValueError('Grasp reference requires one collision sphere per taxel')
        proxy_radius = mj.geom_size[proxy_geometry,0].copy()
        proxy_velocity_ids = np.asarray(balls)
        reference_dofs = np.array([int(mj.joint(f'closure_{side}').dofadr[0]) for side in range(2)])
        joints_ref = mj.dof_jntid[reference_dofs]
        if mj.neq or mj.dof_frictionloss[reference_dofs].any() or mj.jnt_limited[joints_ref].any():
            raise ValueError('The jaw-axis reaction is not identifiable with other constraints active')
        mass_matrix = np.empty((mj.nv,mj.nv))
    lift_slot = int(qstart[lift])
    command = control.joint_target_pos.numpy()
    applied = np.zeros(model.joint_dof_count, dtype=np.float32)
    frames, rows, offsets = [], [], [0]
    body_ids = [obj, *hosts]
    geometry_time = 0.
    external = np.zeros((model.body_count,6),dtype=np.float32)
    count = round(END/dt) if steps is None else min(steps,round(END/dt))
    for step in range(count):
        t = step*dt
        # The jaws are force driven during grasping. Only the carriage has a
        # position servo. The ball remains free from the first to last step.
        jaw_speed = before.joint_qd.numpy()[closing]
        clamp, lift_target = release_plan.commands(t,clamp_peak_N=clamp_peak_N)
        applied[closing] = clamp - 5.*jaw_speed
        # A jaw-side return spring opens the jaws after dropping the sphere.
        if t >= release_plan.open_complete_s:
            applied[closing] -= np.minimum(180.*before.joint_q.numpy()[qstart[jaws]], .20)
        command[lift_slot] = lift_target
        control.joint_target_pos.assign(command)
        control.joint_f.assign(applied)
        before.clear_forces()
        external[obj,3] = torque_peak_Nm*(smooth(t,1.25,.20)[0]-smooth(t,1.85,.15)[0])
        if torque_peak_Nm:
            # Newton body_f and MuJoCo xfrc_applied both use world force/torque
            # at the body's COM; verify the converted field below.
            before.body_f.assign(external)
        sample = step % round(1/(HZ*dt)) == 0
        if sample:
            pose, velocity = before.body_q.numpy()[body_ids], before.body_qd.numpy()[body_ids]
            if record_grasp_reference:
                proxy_velocity = before.body_qd.numpy()[proxy_velocity_ids,:3]
        if hydro:
            pipe.collide(before, contacts)
            hs = pipe.hydroelastic_sdf
            if (int(contacts.rigid_contact_count.numpy()[0]) > capacity or
                any(int(a.numpy()[0]) > b.shape[0] for a,b in zip(hs.iso_buffer_counts, hs.iso_buffer_coords))):
                raise RuntimeError(f'Hydroelastic contact capacity exceeded at {t:g} s')
            if sample:
                surface = hs.get_contact_surface()
                n = int(surface.face_contact_count.numpy()[0])
                if n > surface.max_num_face_contacts:
                    raise RuntimeError(f'Hydroelastic face capacity exceeded at {t:g} s')
                faces = surface.contact_surface_point.numpy()[:3*n].reshape(-1,3,3).copy()
        solver.step(before, after, control, contacts, dt)
        if sample:
            tic = perf_counter()
            actual_external = external[obj].copy() if hydro else solver.mj_data.xfrc_applied[mj.geom_bodyid[target]].copy()
            np.testing.assert_allclose(actual_external,external[obj],rtol=1e-6,atol=1e-10)
            position = solver.mjw_data.geom_xpos.numpy()[0] if hydro else solver.mj_data.geom_xpos
            if not np.allclose(position[target],pose[0,:3],atol=2e-7,rtol=0.):
                raise ValueError('Native and exported sphere pose disagree')
            if not np.isclose(position[support,2]+mj.geom_size[support,2],0.,atol=2e-7):
                raise ValueError('Unexpected native support height')
            acc = (after.body_qd.numpy()[obj].astype(float)-velocity[0])/dt
            native = np.zeros((2,80,3))
            support_force, support_moment, spin = np.zeros(3), np.zeros(3), np.zeros(3)
            hydro_rows = []
            outside = np.zeros((2,3))
            for g0,g1,distance,point,basis,local in read_contacts(solver):
                if target not in (g0,g1) or local[0] <= 0:
                    continue
                other = g0 if g1 == target else g1
                on_ball = basis.T@local[:3]*(1 if g1 == target else -1)
                spin_on_ball = basis.T@local[3:]*(1 if g1 == target else -1)
                moment_on_ball = np.cross(np.asarray(point,dtype=float)-pose[0,:3],on_ball)+spin_on_ball
                if other == support:
                    support_force += on_ball
                    support_moment += moment_on_ball
                elif other in sensors:
                    side, index = sensors[other]
                    spin += moment_on_ball
                    row = np.r_[side,index,point,on_ball,basis[0],distance,local[0]]
                    if hydro:
                        hydro_rows.append(np.r_[row,spin_on_ball])
                    else:
                        native[side,index] += on_ball
                        rows.append(np.r_[row,spin_on_ball] if native_export else row)
                else:
                    raise RuntimeError(f'Unexpected sphere contact at {t:g} s')
            if hydro_rows:
                from scipy.spatial import cKDTree
                from benchmark_v4.readout.vector80.continuum_v41 import hydro_weights
                raw_rows = np.asarray(hydro_rows)
                error, face_ids = cKDTree(faces.mean(axis=1)).query(raw_rows[:,2:5])
                if error.max()>1e-8 or len(np.unique(face_ids))!=len(raw_rows):
                    raise RuntimeError(f'Cannot match solved hydroelastic contact faces at {t:g} s')
                for side in range(2):
                    mask = raw_rows[:,0] == side
                    if not mask.any():
                        continue
                    origin = pose[side+1,:3]
                    local_basis = BASES[side]
                    selected = raw_rows[mask]
                    weights = hydro_weights((selected[:,2:5]-origin)@local_basis,
                        selected[:,5:8], (faces[face_ids[mask]]-origin)@local_basis).tocsc()
                    for j, r in enumerate(selected):
                        a,z = weights.indptr[j:j+2]
                        missing = max(0.,1.-float(weights.data[a:z].sum()))
                        for k, fraction in zip([*weights.indices[a:z], -1], [*weights.data[a:z], missing]):
                            if fraction <= 0.:
                                continue
                            piece = r.copy()
                            piece[1] = k
                            piece[5:8] *= fraction
                            piece[12:] *= fraction
                            if k >= 0:
                                native[side,k] += piece[5:8]
                            else:
                                outside[side] += piece[5:8]
                            rows.append(piece)
            offsets.append(len(rows))
            frames.append(dict(time_s=t, pose=pose, twist=velocity, obj_acc=acc,
                               clamp_N=applied[closing].copy(), native_on_ball_N=native,
                               native_moment_Nm=spin, floor_on_ball_N=support_force,
                               floor_on_ball_world_wrench=np.r_[support_force,support_moment],
                               lift_target_m=command[lift_slot],external_on_ball_world_wrench=actual_external))
            if hydro:
                frames[-1]['outside_on_ball_N'] = outside
            if record_grasp_reference:
                mjdata = solver.mj_data
                mujoco.mj_fullM(mj,mass_matrix,mjdata.qM)
                axial_reaction = -(mass_matrix[reference_dofs]@mjdata.qacc-mjdata.qfrc_smooth[reference_dofs])
                frames[-1].update(jaw_axial_reaction_reference_N=axial_reaction,
                                  spring_proxy_position_world_m=position[proxy_geometry].copy(),
                                  spring_proxy_velocity_world_mps=proxy_velocity.copy())
            geometry_time += perf_counter()-tic
        if hydro and step%2000==0:
            print(f'grasp step {step}/{count}, t={t:.3f}s',flush=True)
        before, after = after, before
    out.mkdir()
    np.savez_compressed(out/'capture.npz', **{k: np.stack([f[k] for f in frames]) for k in frames[0]},
                        native_contact_rows=np.asarray(rows).reshape(-1,16 if native_export else 13),
                        native_contact_offsets=offsets, pad_basis_world=BASES,
                        **({'spring_proxy_radius_m':proxy_radius} if record_grasp_reference else {}))
    extra = {}
    if native_export:
        extra = dict(method='isaac_'+method, capture_sha256=file_hash(out/'capture.npz'),
                     native_contact_columns='side,taxel,point[3],force_on_sphere[3],normal[3],gap,normal_load,torque_on_sphere[3]',
                     complete=count==round(END/dt))
    if hydro:
        extra.update(solver_precision=precision_metadata, hydro_unit_adapter=solver.hydro_unit_adapter,
                     tangential_impratio=impratio,
                     readout_allocation='unreduced native face projected area in each moving pad frame')
    if record_grasp_reference:
        extra['grasp_reference_semantics'] = ('negative jaw-axis (M*qacc-qfrc_smooth), pre-integration collider geometry; '
                                              'native pad force never enters the reference calculation')
    capture_metadata = dict(
        uuid=uuid7(), mass_kg=mass, radius_m=RADIUS, gravity_mps2=GRAVITY, dt_s=dt,
        native_hz=HZ, hold_s=HOLD, spring=cfg.get('mechanics'), native_mu=values['mu'],
        release_protocol=release, opening_s=release_plan.opening_s,
        clamp_peak_command_N_per_jaw=clamp_peak_N,
        floor_wrench_semantics='native world force and moment on sphere at its center of mass, same interval as pad forces',
        sensor_profile=sensor_profile,sensor_config_hash=cfg.get('sensor_config_hash'),
        compiled_geom_solref=compiled_contact,
        external_torque_peak_Nm=torque_peak_Nm,
        external_wrench_semantics='world force then world torque at sphere COM, applied through native body_f; no pose writes',
        shape_label='free rigid sphere', contact_backend=('Newton HydroelasticSDF + MJWarp' if hydro
                                                          else 'Newton SolverMuJoCo, MuJoCo CPU double'),
        runtime={p:importlib.metadata.version(p) for p in ('isaacsim','newton','warp-lang','mujoco')},
        sample_phase='pre-integration pose/twist, native contact on [t,t+dt]',
        native_contact_columns='side, taxel, world point xyz, force on sphere xyz, contact normal xyz, gap, local normal force',
        capture_wall_s=perf_counter()-started, native_export_s=geometry_time,
        source_sha256=file_hash(Path(__file__)), layout_hash=cfg['layout']['layout_hash'],
        assets=cfg['asset'])
    publish_json(out/'capture.json', capture_metadata | extra)
    print(out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    from benchmark_v4.physics.friction_profiles import SPRING_PROFILE
    parser.add_argument('--sensor-profile',choices=(SPRING_PROFILE,))
    parser.add_argument('--torque-peak-nm',type=float,default=0.)
    parser.add_argument('--method',choices=('rigid','spring_balls','hydroelastic'),default='spring_balls')
    parser.add_argument('--native-export',action='store_true')
    parser.add_argument('--share-gpu',action='store_true')
    parser.add_argument('--steps',type=int)
    parser.add_argument('--release',choices=RELEASES,default='air_release')
    parser.add_argument('--record-grasp-reference',action='store_true')
    parser.add_argument('--mass-g',type=int,choices=(10,22),action='append')
    parser.add_argument('--clamp-peak-n',type=float,default=.48)
    parser.add_argument('--hydro-impratio',type=float)
    args = parser.parse_args()
    out = owned_output(args.output)
    configure_isaac('isaac_'+args.method)
    out.mkdir(parents=True)
    for grams in dict.fromkeys(args.mass_g or (10,22)):
        capture(grams/1000., out/f'{grams}g',args.sensor_profile,args.torque_peak_nm,
                method=args.method,native_export=args.native_export,share_gpu=args.share_gpu,steps=args.steps,
                release=args.release,record_grasp_reference=args.record_grasp_reference,
                hydro_impratio=args.hydro_impratio,clamp_peak_N=args.clamp_peak_n)


if __name__ == '__main__':
    main()
