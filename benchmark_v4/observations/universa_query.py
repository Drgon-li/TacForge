"""Exact primitive CSG query for the declared Universa indenter parts.

Same analytic primitive geometry as native dynamics; no convexification of L or
dual heads. Distance is min primitive signed distance (CSG implicit, not exact
interior Euclidean distance at joins); normal-axis depth is separately bracketed.
"""
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

@wp.func
def primitive(p:wp.vec3,h:wp.vec3,kind:int):
    d=float(0.);n=wp.vec3(0.,0.,1.)
    if kind==1:
        r=wp.length(p);d=r-h[0]
        if r>1e-15:n=p/r
    elif kind==2:
        r=wp.sqrt(p[0]*p[0]+p[1]*p[1]);nr=wp.vec3(1.,0.,0.)
        if r>1e-15:nr=wp.vec3(p[0]/r,p[1]/r,0.)
        dz=wp.abs(p[2])-h[2];dr=r-h[0]
        a=wp.max(dr,0.);b=wp.max(dz,0.);out=wp.sqrt(a*a+b*b)
        d=out+wp.min(wp.max(dr,dz),0.);nz=wp.vec3(0.,0.,wp.sign(p[2]))
        if out>1e-15:n=(a*nr+b*nz)/out
        elif dr>dz:n=nr
        else:n=nz
    else:
        q=wp.vec3(wp.abs(p[0])-h[0],wp.abs(p[1])-h[1],wp.abs(p[2])-h[2])
        av=wp.vec3(wp.max(q[0],0.),wp.max(q[1],0.),wp.max(q[2],0.));r=wp.length(av)
        d=r+wp.min(wp.max(q[0],wp.max(q[1],q[2])),0.)
        if r>1e-15:n=wp.vec3(av[0]*wp.sign(p[0]),av[1]*wp.sign(p[1]),av[2]*wp.sign(p[2]))/r
        elif q[0]>q[1] and q[0]>q[2]:n=wp.vec3(wp.sign(p[0]),0.,0.)
        elif q[1]>q[2]:n=wp.vec3(0.,wp.sign(p[1]),0.)
        else:n=wp.vec3(0.,0.,wp.sign(p[2]))
    return d,n

@wp.func
def union_query(p:wp.vec3,transforms:wp.array(dtype=wp.transform),halves:wp.array(dtype=wp.vec3),kinds:wp.array(dtype=int)):
    best=float(1e20);normal=wp.vec3(0.);closest=wp.vec3(0.)
    for j in range(kinds.shape[0]):
        x=wp.transform_point(wp.transform_inverse(transforms[j]),p);d,n=primitive(x,halves[j],kinds[j])
        if d<best:
            best=d;normal=wp.transform_vector(transforms[j],n);closest=wp.transform_point(transforms[j],x-d*n)
    return best,normal,closest

@wp.kernel
def sample(points:wp.array(dtype=wp.vec3),direction:wp.vec3,transforms:wp.array(dtype=wp.transform),halves:wp.array(dtype=wp.vec3),kinds:wp.array(dtype=int),distance:wp.array(dtype=float),depth:wp.array(dtype=float),normal:wp.array(dtype=wp.vec3),closest:wp.array(dtype=wp.vec3),valid:wp.array(dtype=int)):
    i=wp.tid();p=points[i];d,n,cp=union_query(p,transforms,halves,kinds);delta=float(0.);ok=int(1)
    if d<0.:
        low=float(0.);high=float(.0015);below,nn,cc=union_query(p-high*direction,transforms,halves,kinds)
        if below<=0.:ok=0
        else:
            for j in range(24):
                mid=(low+high)*.5;dm,nm,cm=union_query(p-mid*direction,transforms,halves,kinds)
                if dm<0.:low=mid
                else:high=mid
            delta=(low+high)*.5
    distance[i]=d;depth[i]=delta;normal[i]=n;closest[i]=cp;valid[i]=ok

class CompoundQuery:
    def __init__(self,parts,device='cuda:0'):
        self.device=device
        self.transforms=wp.array([wp.transform(p['position'],wp.quat(*p.get('quat_xyzw',[0,0,0,1]))) for p in parts],dtype=wp.transform,device=device)
        self.halves=wp.array([p.get('half',[p.get('radius',0),p.get('radius',0),p.get('half_height',0)]) for p in parts],dtype=wp.vec3,device=device)
        self.kinds=wp.array([{'box':0,'sphere':1,'cylinder':2}[p['type']] for p in parts],dtype=int,device=device)
    def evaluate(self,points_world,centre_world,rotation=np.eye(3),sensor_normal=np.array([0.,0.,1.])):
        if not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-10) or not np.isclose(np.linalg.det(rotation),1):raise ValueError('invalid rotation')
        if not np.isclose(np.linalg.norm(sensor_normal),1,atol=1e-10):raise ValueError('normal must be unit length')
        points=(points_world-centre_world)@rotation;n=len(points)
        arrays=[wp.empty(n,dtype=k,device=self.device) for k in (float,float,wp.vec3,wp.vec3,int)]
        wp.launch(sample,n,[wp.array(points,dtype=wp.vec3,device=self.device),wp.vec3(*(sensor_normal@rotation)),self.transforms,self.halves,self.kinds,*arrays],device=self.device);wp.synchronize_device(self.device)
        d,dep,norm,cp,valid=[a.numpy() for a in arrays];valid=valid.astype(bool)
        for a in (d,dep,norm,cp):a[~valid]=np.nan
        return dict(distance_m=d,depth_m=dep,normal_world=norm@rotation.T,closest_world_m=cp@rotation.T+centre_world,valid=valid)
