"""Owned configurable continuation of frozen finite-bond pad attachment.
No vendor source modification. Same tet construction, rest geometry and mass rule.
"""
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation
def R(q):return Rotation.from_quat(q).as_matrix()
def configure(base,cfg):
    import sensor
    sensor.SIZE[:]=cfg['layout']['size_uvn_m']
    sensor.layout=lambda:np.asarray(cfg['layout']['uv_m'])
    base.attach_pads=lambda b,ids,q:attach_pads(b,ids,q,cfg,base)
    if cfg['material']['objective_strain_viscosity']!=10.:raise ValueError('Inherited strain viscosity is fixed at 10; unsupported override')
    if cfg['contact']['quadrature_per_triangle']!=48:raise ValueError('Inherited quadrature is fixed at 48')

def attach_pads(builder,link_ids,body_poses,cfg,base):
    """Attach pads to the supplied host bodies after forward kinematics and
    before builder finalization. Each pad and its host share the GripperVBD solve.
    """
    SIZE=np.asarray(cfg["layout"]["size_uvn_m"]);GRID=np.asarray(cfg["mesh"]["cells_uvn"]);SPEC=cfg
    E=cfg["material"]["young_pa"];nu=cfg["material"]["poisson"];rho=cfg["material"]["density_kg_m3"]
    frames=base.frames;mounting_report=base.mounting_report
    start_all=builder.particle_count;bottom=[];top=[];body=[];anchor=[];areas=[];material=[];owner=[]
    for pad,((center,basis),link) in enumerate(zip(frames(body_poses,link_ids),link_ids)):
        start=builder.particle_count;cell=SIZE/GRID
        tet_start=len(builder.tet_indices)
        builder.add_soft_grid(pos=wp.vec3(-float(SIZE[0])/2,-float(SIZE[1])/2,0.),rot=wp.quat_identity(),vel=wp.vec3(0.),
            dim_x=int(GRID[0]),dim_y=int(GRID[1]),dim_z=int(GRID[2]),cell_x=float(cell[0]),cell_y=float(cell[1]),cell_z=float(cell[2]),
            density=rho,k_mu=E/(2*(1+nu)),k_lambda=E*nu/((1+nu)*(1-2*nu)),k_damp=0.,particle_radius=cfg["contact"]["particle_radius_m"])
        # 1.2's native k_damp multiplies the elastic Hessian, unlike the
        # accepted strain-rate viscosity. Solver hooks supply that law at eta=10.
        # Material labels must not depend on centimetre/meter-scale float32
        # world-coordinate rounding. Build and classify in the pad frame.
        local=np.asarray(builder.particle_q,dtype=float)[start:].copy()
        world=local@basis.T+center
        builder.particle_q[start:]=world.tolist()
        for ti in range(tet_start,len(builder.tet_indices)):
            ix=np.asarray(builder.tet_indices[ti])-start
            D=np.stack([world[ix[j]]-world[ix[0]] for j in (1,2,3)],axis=1)
            builder.tet_poses[ti]=np.linalg.inv(D)
        bot=np.flatnonzero(np.isclose(local[:,2],0.,atol=1e-7))+start
        tip=np.flatnonzero(np.isclose(local[:,2],SIZE[2],atol=1e-7))+start
        assert len(bot)==len(tip)==int((GRID[0]+1)*(GRID[1]+1))
        a=np.full(len(bot),cell[0]*cell[1])
        for axis in (0,1):a[np.isclose(abs(local[bot-start,axis]),SIZE[axis]/2,atol=1e-7)]*=.5
        bottom.extend(bot);top.append(tip);body.extend([link]*len(bot));areas.extend(a)
        anchor.extend((world[bot-start]-body_poses[link,:3])@R(body_poses[link,3:]))
        material.extend(local);owner.extend([pad]*len(local))
    rest=np.asarray(builder.particle_q,dtype=float);tet=np.asarray(builder.tet_indices,dtype=int)
    own_tet=tet[np.all(tet>=start_all,axis=1)]
    D=np.stack([rest[own_tet[:,j]]-rest[own_tet[:,0]] for j in (1,2,3)],axis=2)
    mass=np.asarray(builder.particle_mass,dtype=float);mass[start_all:]=0
    np.add.at(mass,own_tet.ravel(),np.repeat(rho*abs(np.linalg.det(D))/24,4));builder.particle_mass=mass.tolist()
    tri=np.asarray(builder.tri_indices,dtype=int);tri=tri[np.all(np.isin(tri,np.concatenate(top)),axis=1)]
    return dict(rest=rest,tet=own_tet,pad_tri=tri,bottom=np.array(bottom),top=np.array(top),bond_body=np.array(body),
        anchors=np.array(anchor),areas=np.array(areas),material=np.vstack([np.zeros((start_all,3)),material]),
        owner=np.r_[np.full(start_all,-1),owner],link_ids=link_ids,particle_start=start_all,particle_end=builder.particle_count,
        mounting=mounting_report(),sensor_spec=SPEC)
