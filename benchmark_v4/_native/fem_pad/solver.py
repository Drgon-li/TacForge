"""Version-pinned extension of INSTALLED Newton 1.2.1, never a 1.4 solver.

Two explicit per-colour hooks add finite pad bonds and finite-area contact.
No installed package monkey patch; a private module is compiled in memory.
"""
import hashlib,importlib.metadata,inspect,sys,types
import warp as wp
from newton.solvers import SolverVBD

def native_with_hooks():
    if importlib.metadata.version('newton')!='1.2.1':raise RuntimeError('Requires Newton 1.2.1')
    module=inspect.getmodule(SolverVBD);source=inspect.getsource(module)
    digest=hashlib.sha256(source.encode()).hexdigest()
    changes={
      '            if self.use_particle_tile_solve:':'            self.pad_particle_hook(state_in, color, dt)\n            if self.use_particle_tile_solve:',
      '            wp.launch(\n                kernel=solve_rigid_body,':'            self.pad_body_hook(state_in, color_group, dt)\n            wp.launch(\n                kernel=solve_rigid_body,'}
    for old,new in changes.items():
        if source.count(old)!=1:raise RuntimeError('Upstream solver changed: hook mismatch')
        source=source.replace(old,new)
    name='newton._src.solvers.vbd.isaac6_gripper_121'
    private=types.ModuleType(name);private.__file__=module.__file__;private.__package__=module.__package__
    sys.modules[name]=private;exec(compile(source,module.__file__+'[isolated-pad-hooks]','exec'),private.__dict__)
    return private.SolverVBD,digest

Base,NATIVE_SOLVER_SHA256=native_with_hooks()

@wp.kernel
def sum_rigid_reaction(count:wp.array[int],b0:wp.array[int],b1:wp.array[int],force:wp.array[wp.vec3],body:int,out:wp.array[wp.vec3]):
    i=wp.tid()
    if i<count[0]:
        if b1[i]==body:wp.atomic_add(out,0,force[i])
        elif b0[i]==body:wp.atomic_add(out,0,-force[i])

@wp.kernel
def strain_viscosity(tets:wp.array2d[int],rest:wp.array[wp.mat33],colors:wp.array[int],color:int,
                     x:wp.array[wp.vec3],xp:wp.array[wp.vec3],dt:float,
                     f:wp.array[wp.vec3],h:wp.array[wp.mat33]):
    t,j=wp.tid();p=tets[t,j]
    if colors[p]==color:
        a=tets[t,0];b=tets[t,1];c=tets[t,2];d=tets[t,3];D=rest[t]
        F=wp.matrix_from_cols(x[b]-x[a],x[c]-x[a],x[d]-x[a])*D
        P=wp.matrix_from_cols(xp[b]-xp[a],xp[c]-xp[a],xp[d]-xp[a])*D
        m=wp.vec3(0.)
        if j==0:m=-(D[0]+D[1]+D[2])
        else:m=D[j-1]
        force=wp.vec3(0.);H=wp.mat33(0.)
        scale=10.0/(6.0*wp.determinant(D))
        for u in range(3):
            fu=wp.vec3(F[0,u],F[1,u],F[2,u]);pu=wp.vec3(P[0,u],P[1,u],P[2,u])
            for v in range(u,3):
                fv=wp.vec3(F[0,v],F[1,v],F[2,v]);pv=wp.vec3(P[0,v],P[1,v],P[2,v])
                g=m[u]*fv+m[v]*fu;w=float(2.)
                if u==v:w=1.
                rate=(wp.dot(fu,fv)-wp.dot(pu,pv))/dt
                force-=scale*w*rate*g
                H+=scale*w/dt*wp.outer(g,g)
        wp.atomic_add(f,p,force);wp.atomic_add(h,p,H)

@wp.func
def skew(r:wp.vec3):return wp.mat33(0.,-r[2],r[1],r[2],0.,-r[0],-r[1],r[0],0.)

@wp.kernel
def bond_particle(ids:wp.array[int],body:wp.array[int],anchor:wp.array[wp.vec3],k:wp.array[float],
                  colors:wp.array[int],color:int,x:wp.array[wp.vec3],q:wp.array[wp.transform],
                  f:wp.array[wp.vec3],h:wp.array[wp.mat33]):
    i=wp.tid();p=ids[i]
    if colors[p]==color:
        wp.atomic_add(f,p,-k[i]*(x[p]-wp.transform_point(q[body[i]],anchor[i])))
        wp.atomic_add(h,p,k[i]*wp.identity(3,float))

@wp.kernel
def bond_body(group:wp.array[int],ids:wp.array[int],body:wp.array[int],anchor:wp.array[wp.vec3],k:wp.array[float],
              x:wp.array[wp.vec3],q:wp.array[wp.transform],com:wp.array[wp.vec3],
              f:wp.array[wp.vec3],torque:wp.array[wp.vec3],hll:wp.array[wp.mat33],hal:wp.array[wp.mat33],haa:wp.array[wp.mat33]):
    j,i=wp.tid();b=group[j]
    if body[i]==b:
        target=wp.transform_point(q[b],anchor[i]);r=target-wp.transform_point(q[b],com[b])
        force=k[i]*(x[ids[i]]-target);S=skew(r)
        wp.atomic_add(f,b,force);wp.atomic_add(torque,b,wp.cross(r,force))
        wp.atomic_add(hll,b,k[i]*wp.identity(3,float));wp.atomic_add(hal,b,k[i]*S)
        wp.atomic_add(haa,b,k[i]*S*wp.transpose(S))

class GripperVBD(Base):
    def __init__(self,m,info,rigid_tail_iterations=0,**kw):
        super().__init__(m,integrate_with_external_rigid_solver=False,**kw)
        self.rigid_tail_iterations=rigid_tail_iterations
        self.rigid_reaction=wp.zeros(1,dtype=wp.vec3,device=m.device)
        self.ids=wp.array(info['bottom'],dtype=int,device=m.device)
        self.bodies=wp.array(info['bond_body'],dtype=int,device=m.device)
        self.anchors=wp.array(info['anchors'],dtype=wp.vec3,device=m.device)
        self.stiffness=wp.array(info['areas']*1e10,dtype=float,device=m.device)
        self.pad_tets=wp.array(info.get('tet',[]),dtype=int,ndim=2,device=m.device) if len(info.get('tet',[])) else None
        if self.pad_tets is not None:
            import numpy as np
            x=info['rest'];t=info['tet']
            D=np.stack([x[t[:,j]]-x[t[:,0]] for j in (1,2,3)],axis=2)
            self.pad_rest=wp.array(np.linalg.inv(D),dtype=wp.mat33,device=m.device)
        self.area_contact=None;self.sample_point=None
    def pad_particle_hook(self,state,color,dt):
        wp.launch(bond_particle,len(self.ids),[self.ids,self.bodies,self.anchors,self.stiffness,
            self.model.particle_colors,color,state.particle_q,state.body_q,self.particle_forces,self.particle_hessians])
        if self.pad_tets is not None:
            wp.launch(strain_viscosity,(len(self.pad_tets),4),[self.pad_tets,self.pad_rest,self.model.particle_colors,
                color,state.particle_q,self.particle_q_prev,dt,self.particle_forces,self.particle_hessians])
        if self.area_contact:self.area_contact.particles(self,state,color,dt)
    def _solve_rigid_body_iteration(self,state_in,state_out,control,contacts,dt):
        self.current_control=control
        self.current_contacts=contacts
        super()._solve_rigid_body_iteration(state_in,state_out,control,contacts,dt)
    def _solve_particle_iteration(self,state_in,state_out,contacts,dt,iter_num):
        super()._solve_particle_iteration(state_in,state_out,contacts,dt,iter_num)
        if iter_num==self.iterations-1:
            # Further block minimization of ALL rigid bodies/joints against
            # the last particle iterate. No new time integration or forces.
            for _ in range(self.rigid_tail_iterations):
                self._solve_rigid_body_iteration(state_in,state_out,self.current_control,contacts,dt)
    def pad_body_hook(self,state,group,dt):
        wp.launch(bond_body,(len(group),len(self.ids)),[group,self.ids,self.bodies,self.anchors,self.stiffness,
            state.particle_q,state.body_q,self.model.body_com,self.body_forces,self.body_torques,
            self.body_hessian_ll,self.body_hessian_al,self.body_hessian_aa])
        if self.area_contact:self.area_contact.bodies(self,state,group,dt)
    def _finalize_rigid_bodies(self,state_in,state_out,dt,apply_stick_deadzone):
        if self.area_contact:
            self.area_contact.read(self,state_in,dt)
            b0,b1,p0,p1,f,count=self.collect_rigid_contact_forces(state_in.body_q,self.body_q_prev,self.current_contacts,dt)
            self.rigid_reaction.zero_()
            wp.launch(sum_rigid_reaction,len(f),[count,b0,b1,f,self.area_contact.body,self.rigid_reaction])
        super()._finalize_rigid_bodies(state_in,state_out,dt,apply_stick_deadzone)
