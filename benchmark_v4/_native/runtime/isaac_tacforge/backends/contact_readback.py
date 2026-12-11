"""Compact native contact export, without copying dense solver workspaces.

The force calculation is the installed public MJWarp contact_force API. No
solver inputs, solved forces, contact order or physical timestamps are changed.
"""
import numpy as np
import warp as wp

@wp.kernel
def _pack(count:wp.array[int],geom:wp.array[wp.vec2i],dist:wp.array[float],
          pos:wp.array[wp.vec3],frame:wp.array[wp.mat33],
          force:wp.array[wp.spatial_vector],friction:wp.array[wp.types.vector(length=5,dtype=wp.float32)],out:wp.array2d[float]):
    i=wp.tid()
    if i>=count[0]:return
    out[i,0]=float(geom[i][0]);out[i,1]=float(geom[i][1]);out[i,2]=dist[i]
    for j in range(3):out[i,3+j]=pos[i][j]
    for j in range(3):
        for k in range(3):out[i,6+j*3+k]=frame[i][j,k]
    for j in range(6):out[i,15+j]=force[i][j]
    for j in range(2):out[i,21+j]=friction[i][j]

def read_contacts(solver):
    """List (geom0, geom1, distance, position, contact-frame, local wrench)."""
    if solver.use_mujoco_cpu:
        import mujoco
        data=solver.mj_data;rows=[]
        for i in range(data.ncon):
            c=data.contact[i];force=np.zeros(6)
            mujoco.mj_contactForce(solver.mj_model,data,i,force)
            rows.append((int(c.geom[0]),int(c.geom[1]),float(c.dist),c.pos.copy(),c.frame.reshape(3,3).copy(),force))
        return rows
    d=solver.mjw_data
    if d.nworld!=1:raise ValueError('Single-world contact recorder required')
    n=int(d.nacon.numpy()[0])
    if n>d.naconmax or int(d.nefc.numpy()[0])>d.njmax:raise RuntimeError('Native contact/constraint buffer overflow')
    if n==0:return []
    if solver.mj_model.ngeom>=2**24:raise ValueError('Contact ID exceeds exact packed float range')
    if not hasattr(solver,'_itf_contact_export'):
        cap=d.naconmax;device=solver.model.device
        solver._itf_contact_export=(wp.array(np.arange(cap,dtype=np.int32),dtype=int,device=device),wp.empty(cap,dtype=wp.spatial_vector,device=device),wp.empty((cap,23),dtype=float,device=device))
    ids,force,packed=solver._itf_contact_export
    solver._mujoco_warp.contact_force(solver.mjw_model,d,ids,False,force)
    wp.launch(_pack,n,[d.nacon,d.contact.geom,d.contact.dist,d.contact.pos,d.contact.frame,force,d.contact.friction,packed],device=solver.model.device)
    a=packed.numpy()[:n]
    if not np.isfinite(a).all():raise RuntimeError('Nonfinite native contact export')
    solver._itf_native_mu=a[:,21:23].copy()
    return [(int(r[0]),int(r[1]),float(r[2]),r[3:6].copy(),r[6:15].reshape(3,3).copy(),r[15:21].astype(float)) for r in a]
