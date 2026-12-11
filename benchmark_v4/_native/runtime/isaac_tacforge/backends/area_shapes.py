"""Owned geometry extension; inherits frozen two-way force and quadrature law."""
import numpy as np
import warp as wp
from contact import AreaContact,sdf,mat32

@wp.func
def wedge_distance(p:wp.vec3,half:wp.vec3):
    # Clockwise triangle in (u,n), extruded in v. Exact edge distance.
    vertices=mat32(-half[0],half[2],half[0],half[2],0.,-half[2])
    best=float(1e20);nearest=wp.vec2(0.);inside=bool(True)
    pp=wp.vec2(p[0],p[2])
    for k in range(3):
        a=wp.vec2(vertices[k,0],vertices[k,1]);j=(k+1)%3;b=wp.vec2(vertices[j,0],vertices[j,1]);edge=b-a
        tau=wp.clamp(wp.dot(pp-a,edge)/wp.dot(edge,edge),0.,1.);near=a+tau*edge;delta=pp-near
        outward=wp.vec2(-edge[1],edge[0])
        if wp.dot(pp-a,outward)>0.:inside=False
        ds=wp.length(delta)
        if ds<best:best=ds;nearest=near
    dtri=best;ntri=wp.vec2(0.,-1.)
    if best>1e-12:ntri=wp.normalize(pp-nearest)
    if inside:dtri=-best;ntri=-ntri
    dv=wp.abs(p[1])-half[1];out=wp.vec2(wp.max(dtri,0.),wp.max(dv,0.));d=wp.length(out)+wp.min(wp.max(dtri,dv),0.)
    nt=wp.vec3(ntri[0],0.,ntri[1]);nv=wp.vec3(0.,wp.sign(p[1]),0.);normal=nv
    if wp.length(out)>1e-12:normal=wp.normalize(out[0]*nt+out[1]*nv)
    elif dtri>dv:normal=nt
    return d,normal

@wp.kernel
def detect_union(ids:wp.array[wp.vec3i],w:wp.array[wp.vec3],x:wp.array[wp.vec3],q:wp.array[wp.transform],body:int,
                 part_xform:wp.array[wp.transform],part_half:wp.array[wp.vec3],part_kind:wp.array[int],
                 cp:wp.array[wp.vec3],normal:wp.array[wp.vec3]):
    i=wp.tid();a=ids[i];u=w[i];world=u[0]*x[a[0]]+u[1]*x[a[1]]+u[2]*x[a[2]];bodypoint=wp.transform_point(wp.transform_inverse(q[body]),world)
    distance=float(1e20);closest=wp.vec3(0.);direction=wp.vec3(0.,0.,1.)
    for j in range(part_kind.shape[0]):
        local=wp.transform_point(wp.transform_inverse(part_xform[j]),bodypoint)
        d=float(0.);n=wp.vec3(0.)
        if part_kind[j]==3:d,n=wedge_distance(local,part_half[j])
        else:d,n=sdf(local,part_half[j],part_kind[j])
        if d<distance:
            distance=d;closest=wp.transform_point(part_xform[j],local-d*n);direction=wp.transform_vector(part_xform[j],n)
    cp[i]=closest;normal[i]=direction

class CompoundAreaContact(AreaContact):
    def __init__(self,m,info,body,parts,**kw):
        super().__init__(m,info,body,np.array([.002,.002,.002]),**kw)
        self.sample_normal=wp.zeros(self.n,dtype=float,device=m.device)
        transforms=[];halves=[];kinds=[]
        for part in parts:
            typ=part['type'];kinds.append({'box':0,'sphere':1,'cylinder':2,'mesh':3}[typ])
            transforms.append(wp.transform(part['position'],wp.quat(*part.get('quat_xyzw',[0,0,0,1]))))
            halves.append(part.get('half',[part.get('radius',.002),part.get('radius',.002),part.get('half_height',.002)]))
        self.part_xform=wp.array(transforms,dtype=wp.transform,device=m.device);self.part_half=wp.array(halves,dtype=wp.vec3,device=m.device);self.part_kind=wp.array(kinds,dtype=int,device=m.device)
    def read(self,solver,state,dt):
        super().read(solver,state,dt)
        wp.launch(sample_normal_load,self.n,[self.samples,self.normal,state.body_q,self.body,self.sample_normal])
    def collide(self,state):
        wp.launch(detect_union,self.n,[self.ids,self.w,state.particle_q,state.body_q,self.body,self.part_xform,self.part_half,self.part_kind,self.cp,self.normal])

@wp.kernel
def sample_normal_load(samples:wp.array[wp.vec3], normals:wp.array[wp.vec3],q:wp.array[wp.transform],body:int,out:wp.array[float]):
    i=wp.tid();out[i]=-wp.dot(samples[i],wp.transform_vector(q[body],normals[i]))
