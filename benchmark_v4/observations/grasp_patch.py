"""V4.1 SDF/finite-layer shear candidates over the same recorded grasp.

Fixed pad normals and depth-weighted commanded clamp allocation are inherited
from the accepted SDF archive. Local pressure calibration remains unverified.
The elastic route uses its condensed tangential compliance at fixed normal load;
normal/shear cross-coupling and dynamic material memory are not included here.
"""
from time import perf_counter

import numpy as np
from scipy.linalg import block_diag

from .friction_patch import infer_axial_patch, infer_patch, tangent_bases, point_velocity
from .sdf_grasp import prepare_geometry, contact_patch


def patch_compliance(ids, sides, normals, bases, H):
    matrices=[]
    for side in range(2):
        selected=np.flatnonzero(sides==side)
        if not len(selected):
            continue
        taxels=ids[selected]
        dofs=(3*taxels[:,None]+np.arange(3)).ravel()
        # Compliance uses positive compression; the third basis vector is inward.
        inward = bases[side]*[1.,1.,-1.]
        rotations=[inward.T@T for T in tangent_bases(normals[selected])]
        Q=block_diag(*rotations)
        matrices.append(Q.T@H[np.ix_(dofs,dofs)]@Q)
    return block_diag(*matrices) if matrices else np.empty((0,0))


def sphere_proxy_patch(center, radius, sites, proxy_radius, pad_axis, load_N):
    delta = center-sites
    distance = np.linalg.norm(delta,axis=1)
    overlap = radius+proxy_radius-distance
    ids = np.flatnonzero((overlap>0.)&(distance>0.)&(delta@pad_axis>0.))
    n = delta[ids]/distance[ids,None]
    point = sites[ids]+(proxy_radius[ids]-.5*overlap[ids])[:,None]*n
    weights = overlap[ids]*(n@pad_axis)
    if len(ids) and load_N>0.:
        axial_load = load_N*weights/weights.sum()
    else:
        axial_load = np.zeros(len(ids))
    return overlap,ids,point,axial_load


def estimate_grasp(data, config, response='sdf', *, use_floor_wrench=False, slip_law='saturated',
                   normal_model='pad'):
    if response not in ('sdf','elastic'):
        raise ValueError(response)
    if normal_model not in ('pad','sphere','spring_spheres'):
        raise ValueError(f'Unsupported normal model: {normal_model}')
    if normal_model=='spring_spheres' and slip_law!='dissipative':
        raise ValueError('The spring-proxy and jaw-balance model requires dissipative slip')
    started=perf_counter()
    geometry=prepare_geometry() if normal_model!='spring_spheres' else None
    H=None
    if response=='elastic':
        from benchmark_v4.readout.vector80.response import compliance
        H,_,_=compliance()
    initialization=perf_counter()-started
    basis=data['pad_basis_world']
    mass,radius,mu=(config[k] for k in ('mass_kg','radius_m','native_mu'))
    count=len(data['time_s'])
    force=np.full((count,2,80,3),np.nan)
    friction=np.full_like(force,np.nan)
    normal=np.zeros_like(force)
    query_points=np.full_like(force,np.nan)
    surface_normals=np.full_like(force,np.nan)
    contact_active=np.zeros((count,2,80),bool)
    valid=np.zeros(count,bool)
    residual=np.full((count,6),np.nan)
    status=[]
    timing=[]
    compliance_cache={}
    iterations=np.zeros(count,dtype=int)
    optimization_converged=np.zeros(count,dtype=bool)
    external = data.get('external_on_ball_world_wrench',np.zeros((count,6)))
    if external.shape!=(count,6) or not np.isfinite(external).all():
        raise ValueError('External sphere wrench must be finite world-frame force/torque at COM')
    floor = None
    target_source = 'known gravity and applied world wrench + recorded object acceleration'
    if use_floor_wrench:
        floor = data.get('floor_on_ball_world_wrench')
        if floor is None or floor.shape!=(count,6) or not np.isfinite(floor).all():
            raise ValueError('Floor-conditioned readout requires a complete native floor wrench at sphere COM')
        np.testing.assert_array_equal(floor[:,:3],data['floor_on_ball_N'])
        target_source += ' minus separately recorded native floor wrench at sphere COM'
    if normal_model=='spring_spheres':
        shaped = {'jaw_axial_reaction_reference_N':(count,2),'spring_proxy_radius_m':(2,80),
                  'spring_proxy_position_world_m':(count,2,80,3),'spring_proxy_velocity_world_mps':(count,2,80,3)}
        for key, shape in shaped.items():
            if key not in data or data[key].shape!=shape or not np.isfinite(data[key]).all():
                raise ValueError(f'Missing finite spring-proxy input: {key}')
        if not (data['spring_proxy_radius_m']>0.).all():
            raise ValueError('Spring-proxy radii must be positive')
    for i,(pose,twist,acc,clamp) in enumerate(zip(data['pose'],data['twist'],data['obj_acc'],data['clamp_N'])):
        tic=perf_counter()
        if normal_model=='spring_spheres':
            contacts = [sphere_proxy_patch(pose[0,:3],radius,data['spring_proxy_position_world_m'][i,side],
                                         data['spring_proxy_radius_m'][side],basis[side,:,2],
                                         data['jaw_axial_reaction_reference_N'][i,side]) for side in range(2)]
        else:
            contacts=[contact_patch(geometry,pose[0,:3],pose[side+1,:3],basis[side],radius,clamp[side])
                      for side in range(2)]
        ids=np.concatenate([c[1] for c in contacts])
        points=np.concatenate([c[2] for c in contacts])
        fn=np.concatenate([c[3] for c in contacts])
        sides=np.repeat(np.arange(2),[len(c[1]) for c in contacts])
        active=fn>1e-9
        ids,points,fn,sides=ids[active],points[active],fn[active],sides[active]
        normals=basis[sides,:,2]
        if normal_model!='pad' and len(ids):
            radial = pose[0,:3]-points
            normals = radial/np.linalg.norm(radial,axis=1)[:,None]
            axial_projection = np.einsum('ij,ij->i', normals, basis[sides,:,2])
            if not (axial_projection>0.).all():
                raise ValueError('Sphere contact witness is outside the visible pad hemisphere')
            fn = fn/axial_projection
        query_points[i,sides,ids]=points
        surface_normals[i,sides,ids]=normals
        contact_active[i,sides,ids]=True
        normal[i,sides,ids]=fn[:,None]*normals
        query_s=perf_counter()-tic
        if floor is None and pose[0,2]<=radius+.00015:
            status.append('floor_supported_unsupported')
            timing.append([query_s,0.,perf_counter()-tic])
            continue
        tool_velocity = point_velocity(twist[0,:3],twist[0,3:],points,pose[0,:3])
        pad_velocity = (data['spring_proxy_velocity_world_mps'][i,sides,ids] if normal_model=='spring_spheres'
                        else point_velocity(twist[sides+1,:3],twist[sides+1,3:],points,pose[sides+1,:3]))
        relative = tool_velocity-pad_velocity
        target=np.r_[mass*(acc[:3]+[0,0,config['gravity_mps2']]),.4*mass*radius**2*acc[3:]]-external[i]
        if floor is not None:
            target -= floor[i]
        h=None
        if H is not None and len(ids):
            key=(ids.tobytes(),sides.tobytes(),normals.tobytes())
            if key not in compliance_cache:
                if len(compliance_cache)>=256:
                    compliance_cache.clear()
                compliance_cache[key]=patch_compliance(ids,sides,normals,basis,H)
            h=compliance_cache[key]
        solve_start=perf_counter()
        if normal_model=='spring_spheres' and len(ids):
            fit = infer_axial_patch(points=points,normals=normals,normal_prior=fn,velocity=relative,
                target=target,origin=pose[0,:3],pad_axes=basis[:,:,2],sides=sides,
                axial_target=data['jaw_axial_reaction_reference_N'][i],radius=radius,mu=mu,compliance=h)
        else:
            fit=infer_patch(points_world_m=points,normals_world=normals,normal_force_N=fn,
                relative_velocity_world_mps=relative,required_contact_wrench=target,
                wrench_origin_world_m=pose[0,:3],target_source=target_source,
                mu=mu,reference_length_m=radius,compliance_m_per_N=h,slip_law=slip_law)
        residual[i]=fit.wrench_residual
        iterations[i]=fit.iterations
        optimization_converged[i]=fit.optimization_converged
        valid[i]=fit.valid
        status.append(fit.status)
        if fit.valid:
            force[i]=0.
            friction[i]=0.
            force[i,sides,ids]=fit.force_on_object_world_N
            friction[i,sides,ids]=fit.friction_on_object_world_N
            normal[i,sides,ids]=fit.force_on_object_world_N-fit.friction_on_object_world_N
        timing.append([query_s,perf_counter()-solve_start,perf_counter()-tic])
    return dict(time_s=data['time_s'],force_on_object_world_N=force,friction_on_object_world_N=friction,
        query_points_world_m=query_points,contact_normal_world=surface_normals,contact_active=contact_active,
        normal_on_object_world_N=normal,valid=valid,status=np.asarray(status),wrench_residual=residual,
        timing_s=np.asarray(timing),initialization_s=np.asarray(initialization),
        optimization_iterations=iterations,optimization_converged=optimization_converged),dict(
        response=response,force_semantics='estimated',coupling_mode='observation_only',
        wrench_source=target_source, floor_wrench_conditioned=use_floor_wrench,
        distribution=('affine object and jaw balance, geometric normal prior and friction cone'
                      if normal_model=='spring_spheres' else 'load-weighted minimum norm' if H is None
                      else 'minimum condensed tangential elastic energy'),
        clamp_source=('jaw-axis dynamic balance (M*qacc-qfrc_smooth)' if normal_model=='spring_spheres'
                      else 'recorded jaw joint force including damping; not independent contact-force GT'),
        normal_model={'pad':'fixed pad normals; depth/area/thickness weighted clamp allocation',
                      'sphere':'sphere radial normals; depth/area/thickness weighted axial clamp allocation',
                      'spring_spheres':'recorded spring-collider centers and velocities, analytic sphere SDF, overlap-weighted axial reaction'}[normal_model],
        slip_law=slip_law, slip_policy='instantaneous local speed 0.2 mm/s; no four-sample event confirmation or material history in this response model',
        unsupported=['estimating unmeasured floor contact wrench','calibrated local force accuracy','dynamic elastic memory',
                     'finite-layer normal/shear cross-coupling in this fixed-normal-load candidate'])
