"""Observation-only Coulomb patch inference with declared wrench input.

This solves a force distribution conditioned on a supplied required contact
wrench. Closing that wrench is an algebraic check, not independent validation.
Normals and forces point from the sensor toward the object. No dynamics writes.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class PatchResult:
    force_on_object_world_N: np.ndarray
    friction_on_object_world_N: np.ndarray
    moment_about_origin_world_Nm: np.ndarray
    relative_tangent_velocity_world_mps: np.ndarray
    sliding: np.ndarray
    valid: bool
    status: str
    wrench_residual: np.ndarray
    iterations: int
    target_source: str
    optimization_converged: bool = True
    coupling_mode: str = 'observation_only'


def point_velocity(linear, angular, points, center):
    return np.asarray(linear) + np.cross(np.asarray(angular), np.asarray(points)-center)


def infer_patch(*, points_world_m, normals_world, normal_force_N, relative_velocity_world_mps,
                required_contact_wrench, wrench_origin_world_m, target_source, mu=.5,
                slip_speed_mps=.0002, reference_length_m=.006, compliance_m_per_N=None,
                force_tolerance_N=1e-5, torque_tolerance_Nm=6e-8, slip_law='saturated'):
    """Infer stick forces; sliding follows local relative velocity.

Optional compliance is a positive-definite 2P x 2P operator in the deterministic
local tangent bases returned by tangent_bases(). It selects a minimum elastic
energy solution, replacing the default load-weighted minimum-norm distribution.
Invalid/unresolved output is NaN, including missing force channels.

The dissipative estimate uses motion to constrain the direction of sliding
forces and the Coulomb cone to bound their magnitudes. Saturation is the prior.
"""
    if slip_law not in ('saturated','dissipative'):
        raise ValueError(f'Unsupported slip law: {slip_law}')
    p, n, fn, v, target, origin = [np.asarray(a, float) for a in
        (points_world_m,normals_world,normal_force_N,relative_velocity_world_mps,
         required_contact_wrench,wrench_origin_world_m)]
    count = len(fn)
    if (p.shape != (count,3) or n.shape != p.shape or v.shape != p.shape
            or fn.shape != (count,) or target.shape != (6,) or origin.shape != (3,)
            or mu <= 0 or slip_speed_mps <= 0 or reference_length_m <= 0
            or not target_source or force_tolerance_N <= 0 or torque_tolerance_Nm <= 0
            or not np.isfinite([mu,slip_speed_mps,reference_length_m,force_tolerance_N,torque_tolerance_Nm]).all()
            or np.any(fn < 0) or not all(np.isfinite(a).all() for a in (p,n,fn,v,target,origin))):
        raise ValueError('Invalid patch or undeclared wrench input')
    if not np.allclose(np.linalg.norm(n,axis=1),1.,atol=1e-6,rtol=0):
        raise ValueError('Unit contact normals required')
    H = None
    if compliance_m_per_N is not None:
        H = np.asarray(compliance_m_per_N, float)
        if H.shape != (2*count,2*count) or not np.isfinite(H).all() or not np.allclose(H,H.T,atol=1e-12,rtol=1e-10):
            raise ValueError('Invalid symmetric patch compliance')
        np.linalg.cholesky(H)
    T = tangent_bases(n)
    vt = v-n*np.einsum('ij,ij->i',v,n)[:,None]
    speed = np.linalg.norm(vt,axis=1)
    sliding = (speed >= slip_speed_mps) & (fn > 0)
    normal = fn[:,None]*n
    arms = p-origin
    A = np.concatenate((T, np.cross(arms[:,None,:],T.transpose(0,2,1)).transpose(0,2,1)),axis=1)
    A = A.transpose(1,0,2).reshape(6,2*count)
    normal_wrench = np.r_[normal.sum(0),np.cross(arms,normal).sum(0)]
    x = np.zeros((count,2))
    x[sliding] = -mu*fn[sliding,None]*np.einsum('nij,ni->nj',T[sliding],vt[sliding])/speed[sliding,None]
    unknown_patch = (fn > 0) & ~sliding
    unknown = np.repeat(unknown_patch,2)
    iterations, ok, converged = 0, True, True
    if slip_law=='dissipative' and (fn>0).any():
        scale = np.r_[np.ones(3), np.full(3,1/reference_length_m)]
        x, iterations, converged = _dissipative_forces(
            A*scale[:,None], (target-normal_wrench)*scale, mu*fn, sliding, x, H)
        ok = bool(converged and np.all(np.linalg.norm(x,axis=1)<=mu*fn+1e-9))
    elif unknown.any():
        scale = np.r_[np.ones(3), np.full(3,1/reference_length_m)]
        B = (A[:,unknown]*scale[:,None])
        rhs = (target-normal_wrench-A@x.ravel())*scale
        U,s,V = np.linalg.svd(B,full_matrices=False)
        rank = s > s.max()*1e-10
        projected = U[:,rank].T
        reachable_error = rhs-projected.T@(projected@rhs)
        if np.max(abs(reachable_error)) > min(force_tolerance_N,torque_tolerance_Nm/reference_length_m):
            ok = False
        else:
            caps = mu*fn[unknown_patch]
            weights = np.repeat(caps,2)
            G = np.diag(1/weights) if H is None else H[np.ix_(unknown,unknown)]
            linear = np.zeros(len(weights)) if H is None else H[np.ix_(unknown,~unknown)]@x.ravel()[~unknown]
            C = projected@B
            d = projected@rhs
            # Equality-only minimum-energy solution, then constrained solve only
            # if a friction disk is exceeded. This keeps small sticking patches cheap.
            GiC = np.linalg.solve(G,C.T)
            Gil = np.linalg.solve(G,linear)
            trial = GiC@np.linalg.lstsq(C@GiC,d+C@Gil,rcond=1e-12)[0]-Gil
            if np.any(np.linalg.norm(trial.reshape(-1,2),axis=1) > caps+1e-10):
                scaled_G = G*weights[:,None]*weights[None,:]
                scaled_l = linear*weights
                objective_scale = max(np.linalg.norm(scaled_G,ord=2),1e-30)
                scaled_G /= objective_scale
                scaled_l /= objective_scale
                def disks(y):
                    return 1-np.sum(y.reshape(-1,2)**2,axis=1)
                def disks_jac(y):
                    return (-2*np.eye(len(caps))[:,:,None]*y.reshape(-1,2)[None]).reshape(len(caps),-1)
                fit = minimize(lambda y: .5*y@scaled_G@y+scaled_l@y,trial/weights,
                    jac=lambda y: scaled_G@y+scaled_l,method='SLSQP',
                    constraints=[dict(type='eq',fun=lambda y: C@(weights*y)-d,jac=lambda y: C*weights),
                                 dict(type='ineq',fun=disks,jac=disks_jac)],
                    options=dict(maxiter=100,ftol=1e-11))
                trial, iterations = fit.x*weights, int(fit.nit)
                converged = bool(fit.success)
            ok = bool(converged and np.all(np.linalg.norm(trial.reshape(-1,2),axis=1) <= caps+1e-9))
            x[unknown_patch] = trial.reshape(-1,2)
    friction = np.einsum('nij,nj->ni',T,x)
    force = normal+friction
    moments = np.cross(arms,force)
    residual = np.r_[force.sum(0),moments.sum(0)]-target
    balanced = bool(np.max(abs(residual[:3])) <= force_tolerance_N and
                    np.max(abs(residual[3:])) <= torque_tolerance_Nm)
    ok = ok and balanced
    status = ('mixed' if sliding.any() and unknown_patch.any() else
              'sliding' if sliding.any() else 'sticking' if (fn>0).any() else 'no_contact')
    if not ok:
        status = 'unresolved_wrench_or_friction_capacity' if converged else 'unconverged_distribution'
        force = np.full_like(force,np.nan)
        friction = np.full_like(friction,np.nan)
        moments = np.full_like(moments,np.nan)
    return PatchResult(force,friction,moments,vt,sliding,ok,status,residual,iterations,target_source,converged)


def _dissipative_forces(matrix, target, limits, sliding, saturated, compliance):
    """Solve all friction forces together, with one dissipative ray per slipping point."""
    active = np.flatnonzero(limits>0)
    num_variables = int(np.sum(np.where(sliding[active],1,2)))
    transform = np.zeros((2*len(limits),num_variables))
    lower = np.full(num_variables,-1.)
    prior = np.zeros(num_variables)
    static_pairs = []
    column = 0
    for i in active:
        section = slice(2*i,2*i+2)
        if sliding[i]:
            transform[section,column] = saturated[i]
            lower[column] = 0.
            prior[column] = 1.
            column += 1
        else:
            transform[section,column:column+2] = limits[i]*np.eye(2)
            static_pairs.append((column,column+1))
            column += 2
    pairs = np.asarray(static_pairs,dtype=int).reshape(-1,2)
    if compliance is None:
        weights = np.divide(1.,limits,out=np.zeros_like(limits),where=limits>0)
        energy = transform.T@(np.repeat(weights,2)[:,None]*transform)
    else:
        energy = transform.T@compliance@transform
    energy /= np.linalg.norm(energy,ord=2)
    U, singular, V = np.linalg.svd(matrix@transform,full_matrices=False)
    rank = singular > singular.max(initial=0.)*1e-10
    equality = V[rank]
    rhs = (U[:,rank].T@target)/singular[rank]
    inverse = np.linalg.solve(energy,equality.T)
    start = prior+inverse@np.linalg.solve(equality@inverse,rhs-equality@prior)

    def disks(y):
        return 1.-np.sum(y[pairs]**2,axis=1)

    def disk_derivative(y):
        derivative = np.zeros((len(pairs),num_variables))
        derivative[np.arange(len(pairs))[:,None],pairs] = -2*y[pairs]
        return derivative

    if (start>=lower-1e-10).all() and (start<=1.+1e-10).all() and (disks(start)>=-1e-10).all():
        return (transform@start).reshape(-1,2),0,True
    constraints = [dict(type='eq',fun=lambda y:equality@y-rhs,jac=lambda y:equality)]
    if len(pairs):
        constraints.append(dict(type='ineq',fun=disks,jac=disk_derivative))
    fit = minimize(lambda y:.5*(y-prior)@energy@(y-prior),np.clip(start,lower,1.),
                   jac=lambda y:energy@(y-prior),method='SLSQP',
                   bounds=list(zip(lower,np.ones(num_variables))),constraints=constraints,
                   options=dict(maxiter=120,ftol=1e-11))
    return (transform@fit.x).reshape(-1,2),int(fit.nit),bool(fit.success)


def infer_axial_patch(*, points, normals, normal_prior, velocity, target, origin,
                      pad_axes, sides, axial_target, radius, mu, compliance):
    """Solve compression and shear jointly against the object and two jaw balances."""
    count = len(points)
    tangent = tangent_bases(normals)
    local_speed = np.einsum('nij,ni->nj',tangent,velocity)
    speed = np.linalg.norm(local_speed,axis=1)
    sliding = speed>=.0002
    unit = np.maximum(0.,axial_target).max(initial=0.)
    normal_slots, pairs, lower, prior, bases = [], [], [], [], []
    for i in range(count):
        normal_slots.append(len(bases))
        bases.append((i,normals[i]));lower.append(0.);prior.append(normal_prior[i]/unit)
        if sliding[i]:
            pairs.append([len(bases)])
            bases.append((i,-tangent[i]@(local_speed[i]/speed[i])));lower.append(0.)
            prior.append(mu*normal_prior[i]/unit)
        else:
            pairs.append([len(bases),len(bases)+1])
            bases.extend((i,axis) for axis in tangent[i].T);lower.extend([-np.inf,-np.inf]);prior.extend([0.,0.])
    spread = np.zeros((count,3,len(bases)))
    for column,(i,axis) in enumerate(bases):
        spread[i,:,column] = axis
    arms = points-origin
    element_moment = np.cross(arms[:,None,:],spread.transpose(0,2,1)).transpose(0,2,1)
    bottom = np.zeros((2,len(bases)))
    np.add.at(bottom,sides,np.einsum('ij,ijk->ik',pad_axes[sides],spread))
    constraint = np.vstack((spread.sum(0),element_moment.sum(0)/radius,bottom))
    rhs = np.r_[target[:3],target[3:]/radius,axial_target]/unit
    U,s,V = np.linalg.svd(constraint,full_matrices=False)
    rank = s>s.max()*1e-10
    C,d = V[rank],(U[:,rank].T@rhs)/s[rank]
    prior = np.asarray(prior)
    metric = np.eye(len(prior))
    if compliance is not None:
        P = np.einsum('ijk,ijl->ikl',tangent,spread).reshape(2*count,-1)
        shear = P.T@compliance@P
        metric += shear/np.linalg.norm(shear,ord=2)
    limits = list(zip(lower,np.full(len(prior),np.inf)))

    def cone(x):
        return mu*x[normal_slots]-np.array([np.linalg.norm(x[idx]) for idx in pairs])

    def cone_jac(x):
        J = np.zeros((count,len(prior)))
        J[np.arange(count),normal_slots] = mu
        for i,idx in enumerate(pairs):
            vector = x[idx]
            norm = np.linalg.norm(vector)
            if norm:
                J[i,idx] = -vector/norm
        return J

    projected = prior+C.T@(d-C@prior)
    fit = minimize(lambda x:.5*(x-prior)@metric@(x-prior),np.maximum(projected,lower),
                   jac=lambda x:metric@(x-prior),method='SLSQP',bounds=limits,
                   constraints=[dict(type='eq',fun=lambda x:C@x-d,jac=lambda x:C),
                                dict(type='ineq',fun=cone,jac=cone_jac)],
                   options=dict(maxiter=120,ftol=1e-11))
    iterations = int(fit.nit)
    if not fit.success:
        # Near a cone boundary the exact equalities may be infeasible at the
        # recorded geometry. Search the cone for minimum wrench residual, then
        # apply the same per-axis force/torque tolerances below.
        feasible = np.maximum(fit.x,lower)
        for normal_slot,idx in zip(normal_slots,pairs):
            length = np.linalg.norm(feasible[idx])
            if length:
                feasible[idx] *= min(1.,mu*feasible[normal_slot]/length)
        scale = np.r_[np.ones(3),np.full(3,radius*1e-5/6e-8),np.ones(2)]
        M,b = constraint*scale[:,None],rhs*scale
        fit = minimize(lambda x:.5*np.sum((M@x-b)**2),feasible,
                       jac=lambda x:M.T@(M@x-b),method='SLSQP',bounds=limits,
                       constraints=[dict(type='ineq',fun=cone,jac=cone_jac)],
                       options=dict(maxiter=120,ftol=1e-13))
        iterations += int(fit.nit)
    force = unit*(spread@fit.x)
    normal = unit*fit.x[normal_slots,None]*normals
    moments = np.cross(arms,force)
    residual = np.r_[force.sum(0),moments.sum(0)]-target
    imbalance = unit*(constraint@fit.x-rhs)
    valid = bool(fit.success and (force.shape==(count,3)) and np.isfinite(force).all()
                 and (fit.x[normal_slots]>=0.).all() and (unit*cone(fit.x)>=-1e-9).all()
                 and np.max(abs(imbalance[[0,1,2,6,7]]))<=1e-5 and np.max(abs(residual[3:]))<=6e-8)
    status = 'mixed' if sliding.any() and not sliding.all() else 'sliding' if sliding.any() else 'sticking'
    if not valid:
        force = np.full((count,3),np.nan)
        moments = np.full_like(force,np.nan)
        status = 'unresolved_wrench_or_friction_capacity' if fit.success else 'unconverged_distribution'
    vt = np.einsum('nij,nj->ni',tangent,local_speed)
    return PatchResult(force,force-normal,moments,vt,sliding,valid,status,residual,iterations,
                       'object and jaw-axis independent dynamic references',bool(fit.success))


def tangent_bases(normals):
    n = np.asarray(normals,float)
    seed = np.eye(3)[np.argmin(abs(n),axis=1)]
    u = np.cross(n,seed)
    u /= np.linalg.norm(u,axis=1)[:,None]
    return np.stack((u,np.cross(n,u)),axis=2)
