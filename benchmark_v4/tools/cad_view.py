"""Orthographic display of the registered Universa80 housing and silicone skin."""
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from benchmark_v4.data.sensor_asset import mesh_triangles
from benchmark_v4.data.sensor_contract import sensor_definition


def unit(x):
    return np.asarray(x) / np.linalg.norm(x)


def triangles(rgb, depth, xyz, colors):
    """Opaque triangle rasterization, with larger camera z closer to the eye."""
    for tri, color in zip(xyz, colors):
        x0, y0 = np.maximum(0, np.floor(tri[:, :2].min(0)).astype(int))
        x1, y1 = np.minimum(np.ceil(tri[:, :2].max(0)).astype(int), depth.shape[::-1] - np.ones(2, int))
        if x1 < x0 or y1 < y0:
            continue
        a, b = tri[1] - tri[0], tri[2] - tri[0]
        det = a[0]*b[1] - a[1]*b[0]
        if abs(det) < 1e-10:
            continue
        y, x = np.ogrid[y0:y1+1, x0:x1+1]
        u = ((x+.5-tri[0,0])*b[1] - (y+.5-tri[0,1])*b[0]) / det
        v = (a[0]*(y+.5-tri[0,1]) - a[1]*(x+.5-tri[0,0])) / det
        z = tri[0,2] + u*a[2] + v*b[2]
        window = depth[y0:y1+1, x0:x1+1]
        mask = (u >= 0) & (v >= 0) & (u+v <= 1) & (z > window)
        np.copyto(window, z, where=mask)
        rgb[y0:y1+1, x0:x1+1][mask] = color


def shade(mesh, color, camera):
    normals = np.cross(mesh[:,1]-mesh[:,0],mesh[:,2]-mesh[:,0])
    normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-15)
    light = unit(camera + [-.45,-.25,.7])
    gain = .65 + .45*np.maximum(0,normals@light) + .15*np.maximum(0,normals@unit([-.7,.45,.6]))
    return np.uint8(np.clip(255*np.asarray(color)*gain[:,None],0,255))


def camera_axes(grasp):
    n = unit([.26,-1.,.26] if grasp else [.75,-.98,1.12])
    u = unit(np.cross([0,0,1],n))
    return np.array([u,-np.cross(n,u),n]).T


@lru_cache(maxsize=12)
def pad_sprite(basis_tuple, grasp, scale):
    basis = np.array(basis_tuple).reshape(3,3)
    axes = camera_axes(grasp)
    sensor = sensor_definition()
    meshes = [mesh_triangles(sensor,name) @ basis.T for name in ('housing','silicone')]
    projected = [(world @ axes)*[scale,scale,1.] for world in meshes]
    lo = np.floor(np.min([p[:,:,:2].min((0,1)) for p in projected],axis=0)).astype(int)-1
    hi = np.ceil(np.max([p[:,:,:2].max((0,1)) for p in projected],axis=0)).astype(int)+1
    depth = np.full(tuple((hi-lo+1)[::-1]),-np.inf)
    rgb = np.zeros((*depth.shape,3),np.uint8)
    for name,p,m in zip(('housing','silicone'),projected,meshes):
        p[:,:,:2] -= lo
        triangles(rgb,depth,p,shade(m,sensor['meshes'][name]['display_material']['base_color_rgb'],axes[:,2]))
    return lo,rgb,depth


class PadView:
    """Fixed camera; all object and pad positions are world metres."""
    def __init__(self, grasp, size=(550,380)):
        self.grasp = grasp
        self.width,self.height = size
        self.axes = camera_axes(grasp)
        self.scale = min(self.width/(.070 if grasp else .062),self.height/(.085 if grasp else .048))
        center = [0,0,.026] if grasp else [0,.009,-.003]
        self.offset = np.array([self.width*.50,self.height*.5]) - (np.array(center)@self.axes)[:2]*self.scale
        self.background = np.empty((self.height,self.width,3),np.uint8)
        self.background[:] = np.linspace([247,249,250],[228,234,236],self.height)[:,None,:]

    def project(self, world):
        points = np.asarray(world)@self.axes
        points[...,:2] = points[...,:2]*self.scale+self.offset
        return points

    def frame(self, pads, objects):
        rgb = self.background.copy()
        depth = np.full(rgb.shape[:2],-np.inf)
        for origin,basis in pads:
            lo,colors,z = pad_sprite(tuple(np.ravel(basis)),self.grasp,self.scale)
            o = self.project(origin)
            x,y = np.rint(o[:2]+lo).astype(int)
            x0,y0 = max(x,0),max(y,0)
            x1,y1 = min(self.width,x+z.shape[1]),min(self.height,y+z.shape[0])
            if x1<=x0 or y1<=y0:
                continue
            crop = np.s_[y0-y:y1-y,x0-x:x1-x]
            tile = np.s_[y0:y1,x0:x1]
            layer = z[crop]+o[2]
            mask = layer>depth[tile]
            np.copyto(depth[tile],layer,where=mask)
            np.copyto(rgb[tile],colors[crop],where=mask[:,:,None])
        for kind,pose,size in objects:
            if kind=='sphere':
                self.sphere(rgb,depth,pose[:3],size[0])
            else:
                mesh = primitive(kind,size)
                world = Rotation.from_quat(pose[3:]).apply(mesh.reshape(-1,3)).reshape(mesh.shape)+pose[:3]
                triangles(rgb,depth,self.project(world),shade(world,[.83,.48,.22],self.axes[:,2]))
        return rgb

    def sphere(self,rgb,depth,center,radius):
        x,y,z = self.project(center)
        r = radius*self.scale
        x0,x1=max(0,int(np.floor(x-r))),min(self.width,int(np.ceil(x+r+1)))
        y0,y1=max(0,int(np.floor(y-r))),min(self.height,int(np.ceil(y+r+1)))
        if x1<=x0 or y1<=y0:
            return
        yy,xx=np.ogrid[y0:y1,x0:x1]
        nx,ny=(xx+.5-x)/r,(yy+.5-y)/r
        rr=nx**2+ny**2
        nz=np.sqrt(np.maximum(0,1-rr))
        win=depth[y0:y1,x0:x1]
        hit=(rr<=1)&(z+radius*nz>win)
        gain=.63+.52*np.maximum(0,-.45*nx-.5*ny+.74*nz)
        rgb[y0:y1,x0:x1][hit]=np.clip(gain[hit,None]*[219,137,68],0,255).astype('uint8')
        np.copyto(win,z+radius*nz,where=hit)


def primitive(kind,size):
    if kind=='box':
        v=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])*size
        faces=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
        return v[faces]
    if kind=='cylinder':
        angle=2*np.pi*np.arange(48)/48
        xy=size[0]*np.stack((np.cos(angle),np.sin(angle)),axis=1)
        low=np.c_[xy,np.full(48,-size[1])];high=low.copy();high[:,2]=size[1]
        lo2,hi2=np.roll(low,-1,axis=0),np.roll(high,-1,axis=0)
        return np.concatenate([np.stack(face,axis=1) for face in
                               ((low,lo2,hi2),(low,hi2,high),(low, np.broadcast_to([0,0,-size[1]],low.shape),lo2),
                                (high,hi2,np.broadcast_to([0,0,size[1]],high.shape)))])
    raise ValueError(f'Unsupported display geometry: {kind}')
