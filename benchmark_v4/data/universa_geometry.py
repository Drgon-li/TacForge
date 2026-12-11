"""Universa CAD-derived mechanical geometry; no solver or display offsets.

The original STL remains authoritative. Height-field volume meshes are explicit
piecewise-linear approximations, not a claim of exact CAD tetrahedralization.
"""
from functools import lru_cache
import numpy as np
from scipy.spatial import Delaunay
from benchmark_v4.data.sensor_contract import sensor_definition
from benchmark_v4.data.sensor_asset import mesh_triangles, vertical_intervals

@lru_cache(maxsize=1)
def _surface():
    a=mesh_triangles(sensor_definition(),'silicone')
    cross=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
    a=a[cross[:,2]>1e-18]
    # Conservative 2D binning: every triangle is inserted into EVERY bin its
    # projected bounding box touches. This is not a nearest-centroid shortcut.
    cell=.001;origin=a[:,:,:2].min((0,1));bins={}
    low=np.floor((a[:,:,:2].min(1)-origin-1e-12)/cell).astype(int)
    high=np.floor((a[:,:,:2].max(1)-origin+1e-12)/cell).astype(int)
    for i,(lo,hi) in enumerate(zip(low,high)):
        for u in range(lo[0],hi[0]+1):
            for v in range(lo[1],hi[1]+1):bins.setdefault((u,v),[]).append(i)
    return a,dict(origin=origin,cell=cell,bins={k:np.asarray(v) for k,v in bins.items()})

@lru_cache(maxsize=1)
def _bottom():
    a=mesh_triangles(sensor_definition(),'silicone')
    normal=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
    return a[normal[:,2]<-1e-18]

def cad_intervals(uv):
    """Exact vertical intersections through conservative spatial candidates.

    Large triangles cannot be missed; invalid intersections remain NaN.
    """
    uv=np.asarray(uv,float)
    a,index=_surface();keys=np.floor((uv-index['origin'])/index['cell']).astype(int)
    unique,inverse=np.unique(keys,axis=0,return_inverse=True)
    high=np.full(len(uv),np.nan)
    for i,key in enumerate(unique):
        ids=index['bins'].get(tuple(key))
        if ids is None:continue
        select=np.flatnonzero(inverse==i);tri=a[ids]
        # Use the same exact intersection routine as the independent asset check.
        high[select]=vertical_intervals(tri,uv[select])[:,1]
    bottom=vertical_intervals(_bottom(),uv)[:,0]
    return np.c_[bottom,high]

@lru_cache(maxsize=4)
def volume_mesh(spacing_m=.0005, layers=6):
    """Shared column-extruded FE geometry derived from both CAD envelopes.

    Six layers and a uniform 0.5 mm surface lattice are fixed for this anchor.
    Vertical texture walls and curved boundaries are represented approximately.
    """
    if spacing_m <= 0 or layers < 1:
        raise ValueError('invalid geometry resolution')
    a, _ = _surface()
    lo, hi = a[:, :, :2].min((0, 1)), a[:, :, :2].max((0, 1))
    axes = [np.linspace(lo[j], hi[j], round((hi[j]-lo[j])/spacing_m)+1) for j in range(2)]
    uv = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 2)
    env = cad_intervals(uv)
    good = np.isfinite(env).all(1)&(env[:, 1]-env[:, 0] > 1e-6)
    uv, env = uv[good], env[good]
    tri = np.sort(Delaunay(uv).simplices, axis=1)
    e,f=uv[tri[:,1]]-uv[tri[:,0]],uv[tri[:,2]]-uv[tri[:,0]]
    tri=tri[np.abs(e[:,0]*f[:,1]-e[:,1]*f[:,0])>1e-18]
    tri = tri[np.isfinite(cad_intervals(uv[tri].mean(1))).all(1)]
    used,inverse=np.unique(tri,return_inverse=True)
    uv,env,tri=uv[used],env[used],inverse.reshape(-1,3)
    n = len(uv)
    alpha = np.linspace(0, 1, layers+1)
    x = np.concatenate([np.c_[uv, env[:, 0]+q*(env[:, 1]-env[:, 0])] for q in alpha])
    tets = []
    for layer in range(layers):
        aa, bb, cc = (tri[:, j]+layer*n for j in range(3))
        ap, bp, cp = aa+n, bb+n, cc+n
        tets.extend([np.c_[aa, bb, cc, cp], np.c_[aa, bb, bp, cp], np.c_[aa, ap, bp, cp]])
    tet = np.concatenate(tets)
    D = np.stack([x[tet[:, j]]-x[tet[:, 0]] for j in (1, 2, 3)], axis=2)
    det = np.linalg.det(D)
    neg = det < 0
    tet[neg, 1], tet[neg, 2] = tet[neg, 2].copy(), tet[neg, 1].copy()
    vol = abs(det)/6
    if vol.min() <= 1e-20:
        raise ValueError('degenerate CAD-derived tet')
    top = tri+layers*n
    cross = np.cross(x[top[:, 1]]-x[top[:, 0]], x[top[:, 2]]-x[top[:, 0]])
    flip = cross[:, 2] < 0
    top[flip, 1], top[flip, 2] = top[flip, 2].copy(), top[flip, 1].copy()
    area = np.linalg.norm(cross, axis=1)/2
    projected = abs(cross[:, 2])/2
    bottom_area = np.bincount(tri.ravel(), weights=np.repeat(projected/3, 3), minlength=n)
    test_uv = uv[tri].mean(1)
    exact = cad_intervals(test_uv)[:, 1]
    error = x[top, 2].mean(1)-exact
    return dict(points_m=x, tetrahedra=tet, top_triangles=top, bottom_ids=np.arange(n),
                top_ids=np.arange(n)+layers*n, bottom_area_m2=bottom_area, volume_m3=vol,
                top_area_m2=area, top_projected_area_m2=projected,
                representation='CAD-envelope sampled column mesh; piecewise-linear approximation of texture walls and curved perimeter',
                spacing_m=float(spacing_m), layers=layers,
                surface_centroid_error_max_m=float(abs(error).max()),
                surface_centroid_error_rms_m=float(np.sqrt(np.mean(error**2))))


@lru_cache(maxsize=2)
def checkerboard_mesh(spacing_m=.001,layers=6,diagnostic_only=False):
    """V3's alternating five-tet cells on the SAME Universa CAD node set.

    The few three-corner perimeter cells use conforming prism caps. No missing
    CAD node is filled in. This is a distinct spatial discretization candidate,
    not a relabeling of the default mesh or a calibrated-equivalence claim.
    """
    from itertools import product,permutations
    base=volume_mesh(spacing_m,layers);x=base['points_m'];n=len(base['bottom_ids'])
    us,vs=np.unique(x[:n,0]),np.unique(x[:n,1])
    lookup={(int(np.searchsorted(us,p[0])),int(np.searchsorted(vs,p[1]))):i for i,p in enumerate(x[:n])}
    corners=np.array(list(product(range(2),repeat=3)))
    pattern=np.array([[0,1,2,4],[1,2,3,7],[1,4,5,7],[2,4,6,7],[1,2,4,7]])
    face_pattern=np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]])
    tets=[];full=0;caps=0
    for i in range(len(us)-1):
        for j in range(len(vs)-1):
            cols=[(u,v,lookup[(u,v)]) for u,v in [(i,j),(i,j+1),(i+1,j),(i+1,j+1)] if (u,v) in lookup]
            if len(cols)<3:continue
            for k in range(layers):
                if len(cols)==4:
                    offsets=1-corners if (i+j+k)%2 else corners
                    ids=np.array([lookup[(i+u,j+v)]+(k+w)*n for u,v,w in offsets])
                    tets.extend(ids[pattern].tolist());full+=1
                else:
                    found=None
                    for perm in permutations(cols):
                        a,b,c=[q[2]+k*n for q in perm];ap,bp,cp=a+n,b+n,c+n
                        trial=np.array([[a,b,c,cp],[a,b,bp,cp],[a,ap,bp,cp]])
                        faces=np.sort(trial[:,face_pattern].reshape(-1,3),axis=1)
                        unique,count=np.unique(faces,axis=0,return_counts=True);ext=unique[count==1]
                        valid=True
                        for aa,bb in [(cols[0],cols[1]),(cols[0],cols[2]),(cols[1],cols[2])]:
                            if abs(aa[0]-bb[0])+abs(aa[1]-bb[1])!=1:continue
                            rectangle={aa[2]+k*n,bb[2]+k*n,aa[2]+(k+1)*n,bb[2]+(k+1)*n}
                            pair=[set(f) for f in ext if set(f)<=rectangle]
                            expected={q[2]+level*n for q in (aa,bb) for level in (k,k+1) if (q[0]+q[1]+level)%2}
                            if len(pair)!=2 or pair[0]&pair[1]!=expected:valid=False;break
                        if valid:found=trial;break
                    if found is None:raise ValueError('No conforming CAD perimeter prism cap')
                    tets.extend(found.tolist());caps+=1
    tet=np.asarray(tets,int)
    D=np.stack([x[tet[:,j]]-x[tet[:,0]] for j in (1,2,3)],axis=2);det=np.linalg.det(D)
    neg=det<0;tet[neg,1],tet[neg,2]=tet[neg,2].copy(),tet[neg,1].copy()
    if abs(det).min()<=1e-20:raise ValueError('Degenerate checkerboard cell')
    flat=x.copy();flat[:,2]=(np.arange(len(x))//n)*spacing_m
    reference_D=np.stack([flat[tet[:,j]]-flat[tet[:,0]] for j in (1,2,3)],axis=2)
    folded=int((np.linalg.det(reference_D)<0).sum())
    if folded and not diagnostic_only:
        raise ValueError(f'V3 checkerboard topology folds {folded} cells on warped CAD; cannot repair by swapping tet indices')
    faces=np.sort(tet[:,face_pattern].reshape(-1,3),axis=1)
    unique,count=np.unique(faces,axis=0,return_counts=True)
    if count.max()!=2:raise ValueError('Nonmanifold checkerboard volume')
    top=unique[(count==1)&np.all(unique>=layers*n,axis=1)].copy()
    cross=np.cross(x[top[:,1]]-x[top[:,0]],x[top[:,2]]-x[top[:,0]])
    flip=cross[:,2]<0;top[flip,1],top[flip,2]=top[flip,2].copy(),top[flip,1].copy()
    projected=abs(cross[:,2])/2
    bottom_area=np.bincount((top% n).ravel(),weights=np.repeat(projected/3,3),minlength=n)
    error=x[top,2].mean(1)-cad_intervals(x[top,:2].mean(1))[:,1]
    return dict(base,tetrahedra=tet,top_triangles=top,volume_m3=abs(det)/6,
        top_area_m2=np.linalg.norm(cross,axis=1)/2,top_projected_area_m2=projected,bottom_area_m2=bottom_area,
        surface_centroid_error_max_m=float(abs(error).max()),surface_centroid_error_rms_m=float(np.sqrt(np.mean(error**2))),
        topology='alternating five-tet hexes with conforming three-tet CAD perimeter caps',full_hexes=full,perimeter_prisms=caps,
        folded_relative_to_column_reference=folded,mechanical_use_allowed=folded==0,
        representation=base['representation']+'; independent V3-style checkerboard topology on unchanged CAD nodes')
