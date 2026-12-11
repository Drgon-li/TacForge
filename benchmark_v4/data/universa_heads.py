"""One declared indenter geometry for dynamics, SDF and recorded-state replay.

Only head geometry changes; no material, sphere/spring, solver or trajectory tuning.
Cylinder primitives use local Z as their axis. L is a union of two disjoint-interior
boxes, not its convex hull. All lengths are SI.
"""
import numpy as np
from scipy.spatial.transform import Rotation

HEADS=('flat','sphere','cylinder','bar','l_shape','dual')
TITLES=dict(flat='平头',sphere='球头',cylinder='圆柱侧面',bar='窄条45°',l_shape='L形',dual='双凸点')

def parameters(head):
    if head not in HEADS:raise ValueError(head)
    return dict(flat=dict(shape='flat',size_m=(.010,.008,.002)),
        sphere=dict(shape='sphere',radius_m=.004,size_m=(.008,.008,.008)),
        cylinder=dict(shape='cylinder',radius_m=.003,size_m=(.010,.006,.006)),
        bar=dict(shape='bar',size_m=(.012,.003,.004),yaw_rad=np.pi/4),
        l_shape=dict(shape='l_shape',size_m=(.008,.008,.002)),
        dual=dict(shape='dual',size_m=(.007,.004,.002),spacing_m=.005))[head].copy()

def parts(case):
    head=getattr(case,'head_key',case.shape);p=parameters(head)
    def box(size,pos=(0,0,0),yaw=0):
        return dict(type='box',half=(np.asarray(size)/2).tolist(),position=list(pos),quat_xyzw=[0,0,float(np.sin(yaw/2)),float(np.cos(yaw/2))])
    if head=='sphere':return [dict(type='sphere',radius=p['radius_m'],position=[0,0,0])]
    if head=='cylinder':return [dict(type='cylinder',radius=p['radius_m'],half_height=.005,position=[0,0,0],quat_xyzw=Rotation.from_euler('y',90,degrees=True).as_quat().tolist())]
    if head=='dual':return [box((.002,.004,.002),(x,0,0)) for x in (-.0025,.0025)]
    if head=='l_shape':return [box((.0025,.008,.002),(-.00275,0,0)),box((.0055,.0025,.002),(.00125,-.00275,0))]
    return [box(p['size_m'],yaw=p.get('yaw_rad',0))]

def part_triangles(part,sphere_mesh=None,cylinder_sides=128):
    """Display tessellation only; physical spheres/cylinders remain analytic."""
    from benchmark_v4.data.geometry_catalog import _box_mesh,_horizontal_cylinder_mesh
    typ=part['type']
    if typ=='box':v,f=_box_mesh(np.asarray(part['half'])*2);a=v[f]
    elif typ=='sphere':
        if sphere_mesh is None:
            import trimesh
            mesh=trimesh.creation.icosphere(subdivisions=2);sphere_mesh=mesh.vertices[mesh.faces]
        a=sphere_mesh*part['radius']
    elif typ=='cylinder':
        v,f=_horizontal_cylinder_mesh(2*part['half_height'],part['radius'],cylinder_sides)
        # Helper is along X; Newton primitive is along Z.
        a=v[f]@Rotation.from_euler('y',-90,degrees=True).as_matrix().T
    else:a=np.asarray(part['vertices'])[np.asarray(part['triangles']).reshape(-1,3)]
    rot=Rotation.from_quat(part.get('quat_xyzw',[0,0,0,1])).as_matrix()
    return a@rot.T+part.get('position',[0,0,0])
