"""Universa80 two-jaw FEM grasp candidate with moving finite-area bonds."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from benchmark_v4.data.io import file_hash, publish_json
from benchmark_v4.data.pilot import smooth
from benchmark_v4.data.provenance import uuid7
from benchmark_v4.paths import configure_isaac, owned_output
from benchmark_v4.physics.sdf_grasp_fixture import BASES, DT, END, GRAVITY, HOLD, HZ, RADIUS
from benchmark_v4.physics.universa import flat_case, plan


def det_tets(points, tets):
    """Signed six-fold tetrahedron volumes for the deformation check."""
    x = points[tets]
    return np.einsum('ij,ij->i', x[:,1]-x[:,0], np.cross(x[:,2]-x[:,0], x[:,3]-x[:,0]))


def mount_pads(builder, hosts, origins, cfg, wp):
    from benchmark_v4.data.universa_geometry import volume_mesh

    mesh = volume_mesh(cfg['mesh']['spacing_m'], cfg['mesh']['layers'])
    local = mesh['points_m']
    tet = mesh['tetrahedra']
    bottom = mesh['bottom_ids']
    material = cfg['material']
    young, poisson = material['young_pa'], material['poisson']
    rotations = Rotation.from_matrix(BASES).as_quat()
    for side in range(2):
        builder.add_soft_mesh(
            pos=wp.vec3(*origins[side]), rot=wp.quat(*rotations[side]), scale=1.,
            vel=wp.vec3(0.), vertices=local.tolist(), indices=tet.ravel().tolist(),
            density=material['density_kg_m3'], k_mu=young/(2*(1+poisson)),
            k_lambda=young*poisson/((1+poisson)*(1-2*poisson)), k_damp=0.,
            particle_radius=cfg['contact']['particle_radius_m'])
    n = len(local)
    rest = np.asarray(builder.particle_q, dtype=float)
    # Use the actual placed reference coordinates for clipping and verify
    # quadrature area against those same vertices. Rotation is rigid, but
    # Newton stores placed mesh vertices in float32.
    placed_local = np.concatenate([
        (rest[side*n:(side+1)*n]-origins[side])@BASES[side] for side in range(2)])
    return dict(
        rest=rest, tet=np.concatenate((tet,tet+n)),
        pad_tri=np.concatenate((mesh['top_triangles'],mesh['top_triangles']+n)),
        bottom=np.r_[bottom,bottom+n], bond_body=np.repeat(hosts,len(bottom)),
        anchors=np.concatenate([local[bottom]@basis.T for basis in BASES]),
        areas=np.tile(mesh['bottom_area_m2'],2), material=placed_local,
        owner=np.repeat([0,1],n))


def capture(output, steps=None, share_gpu=False, *, floating_origin=False):
    from benchmark_v4.run import require_idle_gpu
    require_idle_gpu(allow_shared=share_gpu)
    configure_isaac('isaac_flex')
    import newton
    import warp as wp
    from isaac_tacforge.backends.rigid import vendor
    from isaac_tacforge.backends.flex_material import configure

    device = 'cuda:0'
    wp.set_device(device)
    cfg = plan('flex', flat_case())['sensor']
    base = vendor()
    configure(base,cfg)
    from isaac_tacforge.backends.area_shapes import CompoundAreaContact
    from benchmark_v4.physics.fem_stable_contact import install
    from benchmark_v4.readout.vector80.native import fem_weights

    builder = newton.ModelBuilder(gravity=-GRAVITY)
    inertia = wp.mat33(np.eye(3)*.001)
    carriage = builder.add_link(label='lift_carriage', mass=.1, inertia=inertia)
    lift_stiffness = 5000.
    lift_damping = 85.
    # Newton 1.2.1 VBD multiplies target_kd by the effective drive stiffness.
    lift = builder.add_joint_prismatic(-1,carriage,axis=(0,0,1),
        target_ke=lift_stiffness,target_kd=lift_damping/lift_stiffness)
    hosts, jaws = [], []
    origins = np.array([[-(RADIUS+.00075),0,RADIUS],[RADIUS+.00075,0,RADIUS]])
    for side, origin in enumerate(origins):
        jaw = builder.add_link(label=f'jaw_{side}',mass=.03,inertia=inertia)
        joint = builder.add_joint_prismatic(carriage,jaw,parent_xform=wp.transform(origin,wp.quat_identity()),
                                            axis=tuple(BASES[side,:,2]))
        hosts.append(jaw)
        jaws.append(joint)
    builder.add_articulation([lift,*jaws],label='gripper')
    obj = builder.add_link(xform=wp.transform((0,0,RADIUS+.00005),wp.quat_identity()),label='sphere')
    builder.add_articulation([builder.add_joint_free(obj)],label='sphere')
    mass = .010
    surface = newton.ModelBuilder.ShapeConfig(mu=.5, ke=1e6,kd=200.,
        density=mass/(4*np.pi*RADIUS**3/3), has_particle_collision=False)
    builder.add_shape_sphere(obj,radius=RADIUS,cfg=surface,label='target')
    builder.add_shape_box(-1,xform=wp.transform((0,0,-.005),wp.quat_identity()),
                          hx=.06,hy=.06,hz=.005,cfg=surface,label='floor')
    info = mount_pads(builder, hosts, origins, cfg, wp)
    builder.color()
    model = builder.finalize(device=device)
    np.testing.assert_allclose(model.body_mass.numpy()[obj],mass,rtol=1e-6)
    pipe = newton.CollisionPipeline(model,rigid_contact_max=64,soft_contact_max=1)
    contacts = pipe.contacts()
    solver = base.GripperVBD(model,info,rigid_tail_iterations=cfg['solver']['rigid_tail_iterations'],
        iterations=cfg['solver']['iterations'],particle_enable_self_contact=False,
        particle_enable_tile_solve=True,rigid_contact_hard=False,rigid_contact_history=False,
        friction_epsilon=.0001,rigid_avbd_joint_alpha=0.,rigid_body_contact_buffer_size=64)
    area = CompoundAreaContact(model,info,obj,[dict(type='sphere',position=[0,0,0],radius=RADIUS)],
        k=cfg['contact']['k_area_n_m3'],c=cfg['contact']['c_area_ns_m3'],eps=cfg['contact']['friction_epsilon_m_s'])
    area.loads = wp.zeros((2,80),dtype=float,device=device)
    install(area)
    solver.area_contact = area
    solver.stiffness.assign(info['areas']*cfg['mounting']['k_area_n_m3'])
    a,b,ctl = model.state(), model.state(),model.control()
    for state in (a,b):
        newton.eval_fk(model,model.joint_q,model.joint_qd,state)
    # The VBD constructor cloned model.body_q before the state FK above.
    # Synchronize history once so the installed jaw offset isn't a step velocity.
    wp.copy(solver.body_q_prev,a.body_q)
    origin = None
    if floating_origin:
        from floating_origin import FloatingOrigin
        origin = FloatingOrigin(model, solver, a, b, obj)
    np.testing.assert_array_equal(model.body_com.numpy()[obj], 0.)
    lift_slot = int(model.joint_q_start.numpy()[lift])
    jaw_dofs = model.joint_qd_start.numpy()[jaws]
    target = ctl.joint_target_pos.numpy()
    joint_forces = np.zeros(model.joint_dof_count,dtype=np.float32)
    ids = area.ids.numpy()
    barycentric = area.w.numpy()
    weights = fem_weights(dict(points_m=info['material'],sample_ids=ids,
        sample_weights=barycentric,sample_area_m2=area.area.numpy())).tocsc()
    ownership = info['owner'][ids[:,0]]
    det0 = det_tets(info['rest'],info['tet'])
    output.mkdir(parents=True,exist_ok=False)
    offsets,rows,frames = [0],[],[]
    minimum_j = 1.
    phase_samples = {round(time/DT) for time in (0., .40, .65, .95, 1.20, 1.60, 1.945)}
    n_steps = round(END/DT) if steps is None else min(steps,round(END/DT))
    for k in range(n_steps):
        t = k*DT
        pose = a.body_q.numpy()
        velocity = a.body_qd.numpy()
        directions = BASES[:,:,2]
        speed = np.einsum('ij,ij->i',velocity[hosts,:3],directions)
        closure = np.einsum('ij,ij->i',pose[hosts,:3]-origins,directions)
        clamp = .48*(smooth(t,.14,.26)[0]-smooth(t,2.03,.26)[0])-5.*speed
        if t>=2.29:
            clamp -= np.minimum(180.*closure,.20)
        joint_forces[jaw_dofs] = clamp
        target[lift_slot] = .018*smooth(t,.63,.50)[0]
        ctl.joint_f.assign(joint_forces)
        ctl.joint_target_pos.assign(target)
        a.clear_forces()
        sample = k%50==0
        if origin is not None:
            origin.begin()
        pipe.collide(a,contacts)
        area.collide(a)
        solver.step(a,b,ctl,contacts,DT)
        if sample:
            # Compare the solver's position objective with the independent
            # momentum change, before returning poses to world scale.
            solved = b.body_q.numpy()[obj,:3].astype(float)
            predicted = solver.body_inertia_q.numpy()[obj,:3].astype(float)
            inertial_objective_N = mass*(solved-predicted)/(DT*DT)
        for key in ('body_q','body_qd','particle_q','particle_qd'):
            wp.copy(getattr(a,key),getattr(b,key))
        if origin is not None:
            origin.end()
        if sample:
            pose_end = a.body_q.numpy()
            vel_end = a.body_qd.numpy()
            particles = a.particle_q.numpy()
            det_j = det_tets(particles,info['tet'])/det0
            if not np.isfinite(det_j).all() or det_j.min()<=0:
                raise RuntimeError(f'Inverted FEM volume at {t:g} s')
            minimum_j = min(minimum_j,float(det_j.min()))
            force = area.samples.numpy().astype(float)
            normal_load = area.sample_normal.numpy()
            rot = Rotation.from_quat(pose_end[obj,3:])
            normal = rot.apply(area.normal.numpy())
            point = rot.apply(area.cp.numpy())+pose_end[obj,:3]
            pad_point = np.einsum('ij,ijk->ik',barycentric,particles[ids])
            gap = np.einsum('ij,ij->i',pad_point-point,normal)-3.5e-5
            active = np.flatnonzero(normal_load>0.)
            floor = solver.rigid_reaction.numpy()[0].copy()
            native,outside = np.zeros((2,80,3)),np.zeros((2,3))
            for i in active:
                col = i//3
                first,last = weights.indptr[col:col+2]
                fractions = weights.data[first:last]
                side = ownership[i]
                for taxel, part in zip([*weights.indices[first:last],-1],
                                       [*fractions,max(0.,1.-float(fractions.sum()))]):
                    if part<=0.:continue
                    f = part*force[i]
                    if taxel<0:
                        outside[side] += f
                    else:
                        native[side,taxel] += f
                    rows.append(np.r_[side,taxel,point[i],f,normal[i],gap[i],part*normal_load[i],np.zeros(3)])
            offsets.append(len(rows))
            frames.append(dict(time_s=t,interval_end_s=t+DT,pose=pose_end[[obj,*hosts]].copy(),
                twist=vel_end[[obj,*hosts]].copy(),native_on_ball_N=native,outside_on_ball_N=outside,
                native_moment_Nm=np.cross(point[active]-pose_end[obj,:3],force[active]).sum(0),
                floor_on_ball_N=floor,obj_acc=(vel_end[obj].astype(float)-velocity[obj])/DT,
                rigid_inertial_objective_N=inertial_objective_N,
                external_on_ball_world_wrench=np.zeros(6),clamp_N=clamp.copy(),
                lift_target_m=target[lift_slot]))
            if k in phase_samples:
                pad_force = native.sum(axis=1)+outside
                print(f'phase t={t:.3f}s jaw_gap_mm={1000*np.diff(pose_end[hosts,0])[0]:.4f} '
                      f'jaw_z_mm={(1000*pose_end[hosts,2]).tolist()} '
                      f'ball_z_mm={1000*pose_end[obj,2]:.4f} '
                      f'pad_fz_N={pad_force[:,2].tolist()} floor_fz_N={floor[2]:.6g}',flush=True)
        if k%500==0:
            (output/'progress.txt').write_text(f'{k}/{n_steps} at {t:.4f} s\n')
            print(k,n_steps,t,flush=True)
    file = output/'capture.npz'
    np.savez_compressed(file,**{key:np.stack([f[key] for f in frames]) for key in frames[0]},
        native_contact_rows=np.asarray(rows).reshape(-1,16),native_contact_offsets=np.asarray(offsets),
        pad_basis_world=BASES)
    publish_json(output/'capture.json',dict(uuid=uuid7(),method='isaac_flex',
        contact_backend='Newton VBD with two-way area contact',mass_kg=mass,radius_m=RADIUS,
        gravity_mps2=GRAVITY,native_hz=HZ,dt_s=DT,hold_s=HOLD,minimum_tet_J=minimum_j,
        complete=n_steps==round(END/DT),capture_sha256=file_hash(file),
        source_sha256=file_hash(Path(__file__)),mesh=cfg['mesh'],material=cfg['material'],assets=cfg['asset'],
        jaw_history_initialization='solver body_q_prev seeded once from initial FK poses',
        lift_drive=dict(stiffness_N_m=lift_stiffness,nominal_damping_N_s_m=lift_damping,
                        vbd_target_kd=lift_damping/lift_stiffness),
        numerical_frame=('per-step common translation of world, states, history, static shapes and anchors'
                         if origin is not None else 'world'),
        sample_phase='force, pose and twist at interval end; time_s denotes interval start',
        native_contact_columns='side,taxel,tool point,force on sphere,normal,area law gap,normal load,contact couple',
        readout_allocation='native area-sample force allocated by material subtriangle fractions'))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--steps',type=int)
    parser.add_argument('--share-gpu',action='store_true')
    parser.add_argument('--floating-origin',action='store_true')
    args=parser.parse_args()
    capture(owned_output(args.output),args.steps,args.share_gpu,floating_origin=args.floating_origin)
