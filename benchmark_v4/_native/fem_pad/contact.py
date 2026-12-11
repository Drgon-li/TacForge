"""Reference-area pad/rigid contact, two-way INSIDE Newton 1.2 VBD.

Analytic target shapes: box/sphere/cylinder, bound to actual dynamic bodies.
This is an explicit extension, not a native stock sensor or observer.
"""
import numpy as np
import warp as wp
from newton._src.solvers.vbd.particle_vbd_kernels import compute_friction,orthonormal_basis,mat32
from solver import skew
from resolution_rules import refined_rule
from sensor import cell_ids

@wp.func
def sdf(p:wp.vec3,half:wp.vec3,kind:int):
    d=float(0.);n=wp.vec3(1.,0.,0.)
    if kind==1:
        d=wp.length(p)-half[0]
        if wp.length(p)>1e-10:n=wp.normalize(p)
    elif kind==2:
        radial=wp.length(wp.vec2(p[0],p[1]));cv=wp.vec2(radial-half[0],wp.abs(p[2])-half[2])
        co=wp.vec2(wp.max(cv[0],0.),wp.max(cv[1],0.));d=wp.length(co)+wp.min(wp.max(cv[0],cv[1]),0.)
        nr=wp.vec3(1.,0.,0.)
        if radial>1e-10:nr=wp.vec3(p[0]/radial,p[1]/radial,0.)
        nz=wp.vec3(0.,0.,wp.sign(p[2]))
        if wp.length(co)>1e-10:n=wp.normalize(co[0]*nr+co[1]*nz)
        elif cv[0]>cv[1]:n=nr
        else:n=nz
    else:
        v=wp.vec3(wp.abs(p[0])-half[0],wp.abs(p[1])-half[1],wp.abs(p[2])-half[2])
        out=wp.vec3(wp.max(v[0],0.),wp.max(v[1],0.),wp.max(v[2],0.))
        d=wp.length(out)+wp.min(wp.max(v[0],wp.max(v[1],v[2])),0.)
        if wp.length(out)>1e-10:n=wp.cw_mul(wp.normalize(out),wp.vec3(wp.sign(p[0]),wp.sign(p[1]),wp.sign(p[2])))
        else:
            axis=int(0)
            if v[1]>v[axis]:axis=1
            if v[2]>v[axis]:axis=2
            n=wp.vec3(0.);n[axis]=wp.sign(p[axis])
    return d,n

@wp.kernel
def detect(ids:wp.array[wp.vec3i],w:wp.array[wp.vec3],x:wp.array[wp.vec3],q:wp.array[wp.transform],
           body:int,shape:wp.transform,half:wp.vec3,kind:int,cp:wp.array[wp.vec3],normal:wp.array[wp.vec3]):
    i=wp.tid();a=ids[i];u=w[i];p=u[0]*x[a[0]]+u[1]*x[a[1]]+u[2]*x[a[2]]
    T=wp.transform_multiply(q[body],shape);local=wp.transform_point(wp.transform_inverse(T),p)
    d,n=sdf(local,half,kind)
    cp[i]=wp.transform_point(shape,local-d*n);normal[i]=wp.transform_vector(shape,n)

@wp.func
def point_motion(q:wp.transform,previous:wp.transform,p:wp.vec3):
    # Algebraically T(q)p-T(previous)p, without subtracting two millimeter
    # contact points to obtain a sub-nanometer friction displacement.
    rotation=wp.transform_get_rotation(q);old_rotation=wp.transform_get_rotation(previous)
    dq=rotation*wp.quat_inverse(old_rotation);v=wp.vec3(dq[0],dq[1],dq[2])
    old_point=wp.quat_rotate(old_rotation,p)
    dr=2.*wp.cross(v,wp.cross(v,old_point)+dq[3]*old_point)
    return wp.transform_get_translation(q)-wp.transform_get_translation(previous)+dr

@wp.func
def force(a:wp.vec3i,u:wp.vec3,cp:wp.vec3,nlocal:wp.vec3,area:float,body:int,
          x:wp.array[wp.vec3],xp:wp.array[wp.vec3],q:wp.array[wp.transform],qp:wp.array[wp.transform],dt:float,k:float,c:float,eps:float):
    p=u[0]*x[a[0]]+u[1]*x[a[1]]+u[2]*x[a[2]];previous=u[0]*xp[a[0]]+u[1]*xp[a[1]]+u[2]*xp[a[2]]
    target=wp.transform_point(q[body],cp);old=wp.transform_point(qp[body],cp);n=wp.transform_vector(q[body],nlocal)
    gap=wp.dot(p-target,n)-.000035;f=wp.vec3(0.);h=wp.mat33(0.);fn=float(0.)
    if gap<0.:
        dp=u[0]*(x[a[0]]-xp[a[0]])+u[1]*(x[a[1]]-xp[a[1]])+u[2]*(x[a[2]]-xp[a[2]])
        dx=dp-point_motion(q[body],qp[body],cp);vn=wp.dot(dx,n)/dt
        fn=area*(-k*gap-c*wp.min(vn,0.));kn=area*k
        if vn<0.:kn+=area*c/dt
        e0,e1=orthonormal_basis(n);T=mat32(e0[0],e1[0],e0[1],e1[1],e0[2],e1[2])
        ft,ht=compute_friction(.5,fn,T,wp.transpose(T)*dx,eps*dt)
        f=fn*n+ft;h=kn*wp.outer(n,n)+ht
    return f,h,fn,target

@wp.kernel
def on_particles(ids:wp.array[wp.vec3i],w:wp.array[wp.vec3],cp:wp.array[wp.vec3],n:wp.array[wp.vec3],area:wp.array[float],body:int,
                 x:wp.array[wp.vec3],xp:wp.array[wp.vec3],q:wp.array[wp.transform],qp:wp.array[wp.transform],dt:float,k:float,c:float,eps:float,
                 colors:wp.array[int],color:int,fout:wp.array[wp.vec3],hout:wp.array[wp.mat33]):
    i=wp.tid();a=ids[i];u=w[i];f,h,fn,t=force(a,u,cp[i],n[i],area[i],body,x,xp,q,qp,dt,k,c,eps)
    if fn>0.:
        for j in range(3):
            if colors[a[j]]==color:
                wp.atomic_add(fout,a[j],u[j]*f);wp.atomic_add(hout,a[j],u[j]*u[j]*h)

@wp.kernel
def on_body(ids:wp.array[wp.vec3i],w:wp.array[wp.vec3],cp:wp.array[wp.vec3],n:wp.array[wp.vec3],area:wp.array[float],body:int,
            x:wp.array[wp.vec3],xp:wp.array[wp.vec3],q:wp.array[wp.transform],qp:wp.array[wp.transform],dt:float,k:float,c:float,eps:float,
            com:wp.array[wp.vec3],fout:wp.array[wp.vec3],tout:wp.array[wp.vec3],ll:wp.array[wp.mat33],al:wp.array[wp.mat33],aa:wp.array[wp.mat33]):
    i=wp.tid();f,h,fn,target=force(ids[i],w[i],cp[i],n[i],area[i],body,x,xp,q,qp,dt,k,c,eps)
    if fn>0.:
        r=target-wp.transform_point(q[body],com[body]);S=skew(r)
        wp.atomic_add(fout,body,-f);wp.atomic_add(tout,body,wp.cross(r,-f))
        wp.atomic_add(ll,body,h);wp.atomic_add(al,body,S*h);wp.atomic_add(aa,body,S*h*wp.transpose(S))

@wp.kernel
def on_body_chunk(ids:wp.array[wp.vec3i],w:wp.array[wp.vec3],cp:wp.array[wp.vec3],n:wp.array[wp.vec3],area:wp.array[float],body:int,
            x:wp.array[wp.vec3],xp:wp.array[wp.vec3],q:wp.array[wp.transform],qp:wp.array[wp.transform],dt:float,k:float,c:float,eps:float,
            com:wp.array[wp.vec3],fout:wp.array[wp.vec3],tout:wp.array[wp.vec3],ll:wp.array[wp.mat33],al:wp.array[wp.mat33],aa:wp.array[wp.mat33]):
    first=wp.tid()*16;F=wp.vec3(0.);T=wp.vec3(0.);LL=wp.mat33(0.);AL=wp.mat33(0.);AA=wp.mat33(0.)
    active=int(0);center=wp.transform_point(q[body],com[body])
    for j in range(16):
        i=first+j
        if i<ids.shape[0]:
            f,h,fn,target=force(ids[i],w[i],cp[i],n[i],area[i],body,x,xp,q,qp,dt,k,c,eps)
            if fn>0.:
                active=1;r=target-center;S=skew(r)
                F-=f;T+=wp.cross(r,-f);LL+=h;AL+=S*h;AA+=S*h*wp.transpose(S)
    if active:
        wp.atomic_add(fout,body,F);wp.atomic_add(tout,body,T)
        wp.atomic_add(ll,body,LL);wp.atomic_add(al,body,AL);wp.atomic_add(aa,body,AA)

@wp.kernel
def read(ids:wp.array[wp.vec3i],w:wp.array[wp.vec3],cp:wp.array[wp.vec3],n:wp.array[wp.vec3],area:wp.array[float],body:int,
         x:wp.array[wp.vec3],xp:wp.array[wp.vec3],q:wp.array[wp.transform],qp:wp.array[wp.transform],dt:float,k:float,c:float,eps:float,
         owner:wp.array[int],channel:wp.array[int],loads:wp.array2d[float],pad:wp.array[wp.vec3],samples:wp.array[wp.vec3]):
    i=wp.tid();f,h,fn,target=force(ids[i],w[i],cp[i],n[i],area[i],body,x,xp,q,qp,dt,k,c,eps)
    wp.atomic_add(loads,owner[i],channel[i],fn);wp.atomic_add(pad,owner[i],-f);samples[i]=-f

class AreaContact:
    def __init__(self,m,info,body,half,kind=0,shape=None,k=1e11,c=1e6,eps=.0001):
        ids,w,area=refined_rule(info['rest'],info['pad_tri'],2);self.n=len(area);self.body=body
        def arr(v,t):return wp.array(v,dtype=t,device=m.device)
        self.ids=arr(ids,wp.vec3i);self.w=arr(w,wp.vec3);self.area=arr(area,float)
        self.cp=wp.zeros(self.n,dtype=wp.vec3,device=m.device);self.normal=wp.zeros_like(self.cp)
        self.owner=arr(info['owner'][ids[:,0]],int)
        xy=np.einsum('ij,ijk->ik',w,info['material'][ids])[:,:2];self.channel=arr(cell_ids(xy),int)
        self.half=wp.vec3(*half);self.kind=kind;self.shape=shape or wp.transform_identity();self.k=k;self.c=c;self.eps=eps
        self.loads=wp.zeros((2,92),dtype=float,device=m.device);self.pad_force=wp.zeros(2,dtype=wp.vec3,device=m.device);self.samples=wp.zeros_like(self.cp)
        self.body_color=next(i for i,g in enumerate(m.body_color_groups) if body in g.numpy())
        self.group_ptr=m.body_color_groups[self.body_color].ptr
    def collide(self,state):wp.launch(detect,self.n,[self.ids,self.w,state.particle_q,state.body_q,self.body,self.shape,self.half,self.kind,self.cp,self.normal])
    def args(self,s,state,dt):return [self.ids,self.w,self.cp,self.normal,self.area,self.body,state.particle_q,s.particle_q_prev,state.body_q,s.body_q_prev,dt,self.k,self.c,self.eps]
    def particles(self,s,state,color,dt):wp.launch(on_particles,self.n,self.args(s,state,dt)+[s.model.particle_colors,color,s.particle_forces,s.particle_hessians])
    def bodies(self,s,state,group,dt):
        if group.ptr==self.group_ptr:wp.launch(on_body_chunk,(self.n+15)//16,self.args(s,state,dt)+[s.model.body_com,s.body_forces,s.body_torques,s.body_hessian_ll,s.body_hessian_al,s.body_hessian_aa])
    def read(self,s,state,dt):
        self.loads.zero_();self.pad_force.zero_()
        wp.launch(read,self.n,self.args(s,state,dt)+[self.owner,self.channel,self.loads,self.pad_force,self.samples])
