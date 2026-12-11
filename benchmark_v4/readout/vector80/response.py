"""Observation-side three-axis contact estimates on fixed Universa80 CAD."""
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from benchmark_v4.data.sequence import SequenceReader
from benchmark_v4.data.universa_geometry import volume_mesh
from benchmark_v4.observations.material import Material
from benchmark_v4.readout.area import material_area_operator
from .native import BOUNDS, UV, cells_of, load, read

MU = .5
TANGENTIAL_TAU = .001


def tool_twist(state, scene):
    body = scene['indenter_body']
    if 'body_qd' in state:
        return state['body_qd'][:,body]
    # The archived B1/D1 guide uses three world-aligned slides and one yaw.
    velocity = state['qvel']
    pose = state['body_q'][:,body]
    if velocity.ndim!=2 or velocity.shape[1]!=4 or not np.allclose(pose[:,3:5],0,atol=1e-12):
        raise ValueError('Expected the recorded four-DOF fixed-pad fixture')
    return np.column_stack((velocity[:,:3],np.zeros((len(velocity),2)),velocity[:,3]))


def disk(force, limit):
    size = np.linalg.norm(force,axis=-1)
    fraction = np.divide(limit,size,out=np.ones_like(size),where=size>0)
    return force * np.minimum(fraction,1.)[...,None]


def sum_cells(values, ids):
    if values.ndim==1:
        return np.bincount(ids,weights=values,minlength=80)
    return np.column_stack([sum_cells(v,ids) for v in values.T])


@lru_cache(maxsize=1)
def compliance():
    """CAD FE stiffness condensed to uniform projected traction over each taxel."""
    mesh = volume_mesh(.001,3)
    x, tet, vol = (mesh[k] for k in ('points_m','tetrahedra','volume_m3'))
    coords = x[tet]
    grad = np.linalg.inv(np.concatenate((np.ones((len(tet),4,1)),coords),axis=2))[:,1:,:].transpose(0,2,1)
    material = Material(thickness_m=.002)
    shear = material.young_pa/(2*(1+material.poisson))
    lame = 2*shear*material.poisson/(1-2*material.poisson)
    dot = np.einsum('eai,ebi->eab',grad,grad)
    stiffness = lame*np.einsum('eai,ebj->eaibj',grad,grad)
    stiffness += shear*np.einsum('eab,ij->eaibj',dot,np.eye(3))
    stiffness += shear*np.einsum('eaj,ebi->eaibj',grad,grad)
    stiffness *= vol[:,None,None,None,None]
    dofs = (3*tet[:,:,None]+np.arange(3)).reshape(-1,12)
    indices = np.broadcast_to(dofs[:,:,None],(len(tet),12,12))
    K = coo_matrix((stiffness.ravel(),(indices.ravel(),indices.transpose(0,2,1).ravel())),
                   shape=(len(x)*3,)*2).tocsc()
    top = mesh['top_ids']
    local = np.full(len(x),-1)
    local[top] = np.arange(len(top))
    triangles = local[mesh['top_triangles']]
    if (triangles<0).any():
        raise ValueError('Compliance surface is not the CAD top envelope')
    integral, area = material_area_operator(x[top,:2],triangles,UV,BOUNDS)
    if np.min(area)<=0:
        raise ValueError('A taxel lacks material support')
    average = integral.toarray()/area[:,None]
    B = np.zeros((len(x)*3,240))
    for axis, sign in enumerate((1,1,-1)):
        B[3*top+axis,axis::3] = sign*average.T
    keep = np.ones(len(x),bool)
    keep[mesh['bottom_ids']] = False
    free = np.repeat(keep,3)
    load = B[free]
    H = load.T @ splu(K[free][:,free]).solve(load)
    np.testing.assert_allclose(H,H.T,atol=1e-12,rtol=1e-9)
    H = .5*(H+H.T)
    spectral = np.linalg.eigvalsh(H)
    if spectral[0]<=0:
        raise ValueError('Condensed compliance must have positive elastic energy')
    return H, float(spectral[-1]), float(spectral[-1]/spectral[0])


def solve_elastic(H, rate, depth, active, motion, previous):
    """Enforce normal complementarity and Coulomb return on the reduced patches."""
    if not active.any():
        return np.zeros((80,3)), True, 0
    slots = np.flatnonzero(np.repeat(active,3))
    matrix = H[np.ix_(slots,slots)]
    old_displacement = (H @ previous.reshape(-1)).reshape(80,3)
    target = np.column_stack((old_displacement[active,:2] + motion[active],depth[active]))
    force = previous[active].copy()
    for step in range(700):
        residual = target - (matrix @ force.ravel()).reshape(-1,3)
        trial = force + rate*residual
        trial[:,2] = np.maximum(0.,trial[:,2])
        trial[:,:2] = disk(trial[:,:2],MU*trial[:,2])
        change = np.max(np.abs(trial-force))
        force = trial
        if change<=1e-7 + 1e-7*np.max(np.abs(force)):
            break
    full = np.zeros((80,3))
    full[active] = force
    return full, step<699, step+1


def estimate(method, raw, observation, t):
    sequence = SequenceReader(observation/'raw/manifest.json')
    blocks = (sequence.block(i) for i in range(len(sequence.m['blocks'])))
    return estimate_blocks(method, raw, t, sequence.reference(), blocks)


def estimate_blocks(method, raw, t, ref, blocks, *, modulus_scale=1., contact_clearance_m=0.):
    """Evaluate the same response laws for a stream of valid geometry queries."""
    if not np.isfinite(modulus_scale) or modulus_scale<=0:
        raise ValueError('Effective modulus scale must be finite and positive')
    if not np.isfinite(contact_clearance_m) or contact_clearance_m<0:
        raise ValueError('Contact clearance must be finite and nonnegative')
    positions = ref['query_world_m'].astype(float)
    thickness = ref['local_thickness_m'].astype(float)
    area = ref['quadrature_projected_area_m2'].astype(float)
    ids = cells_of(positions[:,:2])
    if np.any(ids<0) or np.any(thickness<=0) or np.any(area<=0):
        raise ValueError('Expected fixed valid quadrature on the declared active footprint')
    st = load(raw/'native/state.npz','time_s','body_q','body_qd','qvel')
    scene = read(raw/'scene.json')
    pose = st['body_q'][:,scene['indenter_body']]
    speed = tool_twist(st,scene)
    np.testing.assert_array_equal(t,st['time_s'])
    # All approved fixtures have translation and at most yaw. A CAD point
    # and its axis-projected tool witness have identical tangential spin speed.
    if np.max(np.abs(speed[:,3:5]))>1e-8:
        raise ValueError('Roll/pitch needs the actual tool witness point per query')
    fields = np.zeros((len(t),80,3))
    valid = np.ones(fields.shape,bool)
    area_by_cell = sum_cells(area,ids)
    previous_active = np.zeros(len(positions),bool)
    last_active_cell = np.zeros(80,bool)
    memory = np.zeros((len(positions),2))
    previous_force = np.zeros((80,3))
    material = Material(thickness_m=.002)
    k_t = (modulus_scale*material.young_pa)/(2*(1+material.poisson)*thickness)
    max_strain = np.zeros(len(t))
    iterations = np.zeros(len(t),dtype=np.int32)
    yaw_moment = np.full(len(t),np.nan)
    if method=='elastic':
        H, largest, condition = compliance()
        H, largest = H/modulus_scale, largest/modulus_scale
    start = 0
    for block in blocks:
        ts = block['time_s']
        np.testing.assert_array_equal(ts,t[start:start+len(ts)])
        for j in range(len(ts)):
            i = start+j
            available = block['valid'][j]
            depth = block['depth_m'][j].astype(float)
            if not available.all() or not np.isfinite(depth).all():
                fields[i] = np.nan
                valid[i] = False
                memory.fill(0)
                previous_force.fill(0)
                previous_active.fill(False)
                last_active_cell.fill(False)
                continue
            normal = modulus_scale*block['estimated_axis_force_N'][j].astype(float)
            if contact_clearance_m:
                depth = np.maximum(0., depth-contact_clearance_m)
                normal = np.where(depth>0.,np.maximum(0.,normal-modulus_scale*material.young_pa*area
                                                       /thickness*contact_clearance_m),0.)
            active = depth>0
            max_strain[i] = np.max(np.maximum(depth,0)/thickness)
            rel = positions[:,:2]-pose[i,:2]
            motion_rate = speed[i,:2]+speed[i,5]*np.column_stack((-rel[:,1],rel[:,0]))
            dt = float(t[i]-t[i-1]) if i else .01
            if method=='sdf':
                memory[~(active & previous_active)] = 0.
                proposal = memory + motion_rate*dt
                damping = k_t[:,None]*TANGENTIAL_TAU*motion_rate
                trial = k_t[:,None]*proposal + damping
                limit = MU*normal/area
                traction = disk(trial,limit)
                slipped = active & (np.linalg.norm(trial,axis=1)>limit)
                memory[active] = proposal[active]
                memory[slipped] = (traction[slipped]-damping[slipped])/k_t[slipped,None]
                memory[~active] = 0.
                fields[i] = sum_cells(np.column_stack((traction*area[:,None],-normal)),ids)
                yaw_moment[i] = np.sum((rel[:,0]*traction[:,1]-rel[:,1]*traction[:,0])*area)
                previous_active = active
            else:
                depth_cell = sum_cells(np.maximum(0.,depth)*area,ids)/area_by_cell
                active_cell = depth_cell>0
                contact_area = sum_cells(area*active,ids)
                motion = sum_cells(motion_rate*(area*active)[:,None],ids)
                motion = np.divide(motion*dt,contact_area[:,None],out=np.zeros_like(motion),
                                   where=contact_area[:,None]>0)
                motion[~last_active_cell] = 0.
                force, converged, iterations[i] = solve_elastic(H,1/largest,depth_cell,active_cell,
                                                                motion,previous_force)
                if converged:
                    previous_force = force
                    fields[i] = force*(1,1,-1)
                    arm = UV - pose[i,:2]
                    yaw_moment[i] = np.sum(arm[:,0]*force[:,1]-arm[:,1]*force[:,0])
                    last_active_cell = active_cell
                else:
                    fields[i] = np.nan
                    valid[i] = False
                    previous_force.fill(0)
                    last_active_cell.fill(False)
        start += len(ts)
    if start!=len(t):
        raise ValueError('Observation blocks do not cover the parent trajectory')
    valid_rows = valid.all((1,2))
    if valid_rows.any():
        f = fields[valid_rows]
        limit = MU*(-f[...,2])
        friction_excess = max(0.,float((np.linalg.norm(f[...,:2],axis=-1)-limit).max()))
        if friction_excess>1e-8:
            raise ValueError('Friction cone violation')
    else:
        friction_excess = None
    dt = float(read(raw/'config.json')['scenario']['dt_s'])
    arrays = dict(time_s=t,force_sample_time_s=t,step_start_s=t,step_end_s=t+dt,
                  force_uvn_N=fields,valid=valid,taxel_uv_m=UV,sensor_basis_world=np.eye(3),
                  outside_array_uvn_N=np.zeros((len(t),3)),source_total_uvn_N=fields.sum(1),
                  geometric_overlap_to_thickness=max_strain,estimated_yaw_moment_Nm=yaw_moment)
    metrics = dict(coupling_mode='observation_only',mu=MU,invalid_frames=int((~valid_rows).sum()),
                   effective_modulus_scale=float(modulus_scale), effective_young_pa=float(material.young_pa*modulus_scale),
                   contact_clearance_m=float(contact_clearance_m),
                   max_geometric_overlap_fraction=float(max_strain.max()),
                   friction_cone_excess_N=friction_excess)
    if method=='elastic':
        metrics.update(model='240-component three-axis finite-layer compliance, clamped CAD underside; projected contact solve',
                       compliance_condition=condition, max_contact_iterations=int(iterations.max()),
                       mesh_spacing_m=.001,mesh_layers=3,support='positive-depth candidate taxels')
        arrays['contact_iterations']=iterations
    else:
        metrics.update(model='SDF normal estimate with local shear springs and Coulomb return',
                       tangential_damping_time_s=TANGENTIAL_TAU,driver='actual tool twist relative to fixed CAD')
    return arrays, metrics
