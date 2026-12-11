"""Diagnostic-only subdivision of contact quadrature, no new physical nodes."""
import numpy as np


def refined_rule(rest, triangles, level=0):
    if not 0 <= level <= 5:
        raise ValueError("Diagnostic subdivision level must be 0..5")
    triangles=np.asarray(triangles,dtype=int)
    cells=np.eye(3)[None]
    for _ in range(level):
        a,b,c=cells[:,0],cells[:,1],cells[:,2]
        ab,bc,ca=(a+b)/2,(b+c)/2,(c+a)/2
        cells=np.stack([np.stack([a,ab,ca],axis=1),np.stack([ab,b,bc],axis=1),
                        np.stack([ca,bc,c],axis=1),np.stack([ab,bc,ca],axis=1)],axis=1).reshape(-1,3,3)
    rule=np.array([[2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]])
    weights=np.einsum('qi,cij->cqj',rule,cells).reshape(-1,3)
    xyz=rest[triangles]
    area=np.linalg.norm(np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]),axis=1)/2
    n=len(weights)
    return np.repeat(triangles,n,axis=0),np.tile(weights,(len(triangles),1)),np.repeat(area/n,n)
