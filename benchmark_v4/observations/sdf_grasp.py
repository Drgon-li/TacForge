"""Observation-only sphere SDF, Coulomb friction and Universa80 readout."""

from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from benchmark_v4.observations.universa import surface_quadrature
from benchmark_v4.readout.vector80.native import cells_of


SLIP_MPS = .0002
FORCE_TOL_N = 1e-5


def prepare_geometry():
    points, area, thickness, _ = surface_quadrature()
    return points, area/thickness, cells_of(points[:,:2])


def contact_patch(geometry, center, pad, basis, radius, clamp_n):
    """Analytic sphere SDF and normal-axis penetration on the reference CAD."""
    points, area_over_thickness, cell = geometry
    local_center = (center-pad) @ basis
    delta = points-local_center
    radial2 = np.einsum('ij,ij->i',delta[:,:2],delta[:,:2])
    candidate = radial2 < radius**2
    depth = np.zeros(len(points))
    depth[candidate] = np.maximum(
        delta[candidate,2]+np.sqrt(radius**2-radial2[candidate]),0.)
    active = candidate & (depth > 0) & (delta[:,2] < 0)
    depth[~active] = 0.
    ids = cell[active]
    w = depth[active]*area_over_thickness[active]
    total = np.bincount(ids, weights=w, minlength=80)
    loaded = np.flatnonzero(total)
    p = points[active].copy()
    p[:,2] -= depth[active]
    centroid = np.stack([np.bincount(ids, weights=w*x, minlength=80) for x in p.T],axis=1)
    centroid = centroid[loaded] / total[loaded,None]
    force = np.maximum(clamp_n,0.)*total[loaded]/max(float(total.sum()),1e-30)
    return depth, loaded, pad+centroid @ basis.T, force


def stick_solution(A, target, caps):
    """Minimum weighted squared shear with grip budget and 6-D equilibrium."""
    U,S,V = np.linalg.svd(A*np.repeat(np.sqrt(caps),2), full_matrices=False)
    rank = S > S.max()*1e-10
    P = U[:,rank].T
    if np.linalg.norm(target-P.T@(P@target)) > FORCE_TOL_N:
        return None
    x = np.repeat(np.sqrt(caps),2)*(V[rank].T @ ((P@target)/S[rank]))
    if np.all(np.linalg.norm(x.reshape(-1,2),axis=1) <= caps+1e-10):
        return x
    if np.linalg.norm(target[:3]) > caps.sum()+FORCE_TOL_N:
        return None

    B = P@A
    coefficients = np.repeat(caps,2)
    scaled_matrix = B*coefficients
    unit = np.eye(len(caps))
    limit = lambda v: 1.-np.einsum('ij,ij->i',v.reshape(-1,2),v.reshape(-1,2))
    grad_limit = lambda v: (-2.*unit[:,:,None]*v.reshape(-1,2)[None,:,:]).reshape(len(caps),-1)
    start = x/coefficients
    fit = minimize(lambda v: .5*np.dot(v*coefficients,v), start,
                   jac=lambda v: coefficients*v, method='SLSQP',
                   constraints=[dict(type='eq',fun=lambda v: scaled_matrix@v-P@target,
                                     jac=lambda v: scaled_matrix),
                                dict(type='ineq',fun=limit,jac=grad_limit)],
                   options=dict(maxiter=40,ftol=1e-10))
    x = fit.x*coefficients
    if np.linalg.norm(A@x-target) <= FORCE_TOL_N and np.min(limit(fit.x)) >= -1e-7:
        return x
    return None


def estimate(data, config):
    start = perf_counter()
    geometry = prepare_geometry()
    init = perf_counter()-start
    radius, mass, mu = (config[key] for key in ('radius_m','mass_kg','native_mu'))
    mg = mass*config['gravity_mps2']
    basis = data['pad_basis_world']
    samples = len(data['time_s'])
    shear = np.full((samples,2,80,3),np.nan)
    normal = np.zeros_like(shear)
    moments = np.full((samples,3),np.nan)
    speed = np.zeros(samples)
    states, budget, times = [], [], []
    depths = np.empty((samples,2,len(geometry[0])),dtype=np.float32)
    for i, (pose, twist, acc, clamp) in enumerate(zip(data['pose'],data['twist'],data['obj_acc'],data['clamp_N'])):
        started = perf_counter()
        contacts = [contact_patch(geometry,pose[0,:3],pose[1+s,:3],basis[s],radius,clamp[s])
                    for s in range(2)]
        patch_time = perf_counter()-started
        for side_index, item in enumerate(contacts):
            depths[i,side_index] = item[0]
        ids = np.concatenate([c[1] for c in contacts])
        points = np.concatenate([c[2] for c in contacts])
        fn = np.concatenate([c[3] for c in contacts])
        side = np.repeat(np.arange(2),[len(c[1]) for c in contacts])
        active = fn > 1.e-9
        ids, points, fn, side = ids[active], points[active], fn[active], side[active]
        nforce = fn[:,None]*basis[side,:,2]
        normal[i,side,ids] = nforce
        budget.append(fn.sum()*mu)
        arms = points-pose[0,:3]
        tangents = basis[side,:,:2]
        relative = (twist[0,:3]+np.cross(twist[0,3:],arms)-
                    twist[side+1,:3]-np.cross(twist[side+1,3:],points-pose[side+1,:3]))
        v = np.einsum('mji,mj->mi',tangents,relative)
        slip_speed = np.linalg.norm(v,axis=1)
        speed[i] = slip_speed.max(initial=0.)
        solve_tic = perf_counter()
        state = 'no_contact'
        if pose[0,2] <= radius+.00015:
            state = 'floor_supported'
        elif len(ids):
            inertial = np.r_[mass*acc[:3], .4*mass*radius**2*acc[3:]/radius]
            wrench = inertial+np.r_[[0.,0.,mg],np.zeros(3)]
            wrench -= np.r_[nforce.sum(axis=0),np.cross(arms,nforce).sum(axis=0)/radius]
            torques = np.cross(arms[:,None,:],tangents.transpose(0,2,1))/radius
            A = np.concatenate([tangents.transpose(0,2,1),torques],axis=2).reshape(-1,6).T
            sliding = slip_speed >= SLIP_MPS
            ft = np.zeros_like(v)
            caps = mu*fn
            ft[sliding] = -caps[sliding,None]*v[sliding]/slip_speed[sliding,None]
            unknown = np.repeat(~sliding,2)
            remainder = wrench-A@ft.ravel()
            fit = stick_solution(A[:,unknown],remainder,caps[~sliding]) if unknown.any() else None
            if fit is not None:
                ft[~sliding] = fit.reshape(-1,2)
                state = 'mixed' if sliding.any() else 'sticking'
            elif sliding.all():
                state = 'sliding'
            else:
                state = 'unresolved'
            if state != 'unresolved':
                f = np.einsum('mji,mi->mj',tangents,ft)
                shear[i] = 0.
                shear[i,side,ids] = f
                moments[i] = np.cross(arms,nforce+f).sum(axis=0)
        else:
            shear[i] = 0.
            moments[i] = 0.
        states.append(state)
        times.append([patch_time,perf_counter()-solve_tic,perf_counter()-started])
    return dict(shear_world_N=shear,normal_world_N=normal,moment_world_Nm=moments,mode=np.asarray(states),
                peak_reference_slip_speed_mps=speed,friction_capacity_N=np.asarray(budget),
                depth_m=depths,query_uv_m=geometry[0][:,:2],
                phase_times_s=np.asarray(times),cad_setup_s=init)
