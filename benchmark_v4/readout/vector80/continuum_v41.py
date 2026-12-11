"""Conservative area-integrated V4.1 force, local friction and retained moments."""
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree

from benchmark_v4.data.io import file_hash
from benchmark_v4.data.sensor_contract import sensor_definition
from benchmark_v4.readout.continuum import overlap_operator
from .interface import contact_array
from .native import load, read, UV, cells_of, cells, fem_weights
from .v41_export import publish_episode


def hydro_weights(points,forces,faces):
    if len(points)!=len(faces):
        raise ValueError('Contact count and surface-face count differ')
    count=len(points)
    if not count:
        return coo_matrix((80,0)).tocsr()
    centers=faces.mean(1)
    if np.max(np.linalg.norm(centers-points,axis=1))>1e-8:
        distance,index=cKDTree(centers).query(points)
        if distance.max()>1e-8 or len(np.unique(index))!=count:
            raise ValueError('No unique native contact-face correspondence')
        faces=faces[index]
    uv=faces[...,:2]
    ids=cells_of(uv)
    regular=(ids[:,0]>=0)&(ids==ids[:,:1]).all(1)
    a,b=uv[:,1]-uv[:,0],uv[:,2]-uv[:,0]
    projected=abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])*.5
    if np.any((projected<=1e-24)&(np.linalg.norm(forces,axis=1)>1e-15)):
        raise ValueError('Loaded face has degenerate projected area')
    row=ids[regular,0].tolist()
    col=np.flatnonzero(regular).tolist()
    value=[1.]*len(row)
    crossing=np.flatnonzero((~regular)&(projected>1e-24))
    if len(crossing):
        overlap,area=overlap_operator(uv[crossing],cells())
        fraction=(overlap@diags(1/area)).tocoo()
        row+=fraction.row.tolist()
        col+=crossing[fraction.col].tolist()
        value+=fraction.data.tolist()
    return coo_matrix((value,(row,col)),shape=(80,count)).tocsr()


def export_continuum(raw,output):
    raw=Path(raw)
    cfg=read(raw/'config.json')
    method=cfg.get('method',cfg.get('sensor',{}).get('method'))
    if method not in ('flex','hydroelastic') or read(raw/'COMPLETE.json')['status']!='CAPTURE_COMPLETE':
        raise ValueError('Expected complete Isaac continuum source')
    for name,digest in read(raw/'hashes.json')['files'].items():
        if file_hash(raw/name)!=digest:
            raise ValueError('Changed raw input: '+name)
    st,ref,c=(load(raw/'native'/name) for name in ('state.npz','reference.npz','contacts.npz'))
    np.testing.assert_array_equal(ref['taxel_uv_m'],UV)
    rows,offsets=c['records'],c['offsets']
    t=st.get('sample_state_time_s',st['time_s'])
    if (rows.ndim!=2 or rows.shape[1]!=29 or offsets.shape!=(len(t)+1,)
            or offsets[0]!=0 or offsets[-1]!=len(rows) or np.any(np.diff(offsets)<0)):
        raise ValueError('Unsupported continuum contact schema')
    np.testing.assert_allclose(np.diff(t),.005,atol=1e-9,rtol=0)
    taxels=np.asarray(sensor_definition()['layout']['surface_xyz_m'])
    if method=='flex':
        W=fem_weights(ref)
    else:
        surface=load(raw/'native/hydro_surface.npz')
    frames=[]
    for i,(start,end) in enumerate(zip(offsets[:-1],offsets[1:])):
        r=rows[start:end]
        if method=='flex':
            ids=r[:,0].astype(int)
            if not np.array_equal(ids,r[:,0]) or np.any(ids<0) or np.any(ids>=len(ref['sample_ids'])):
                raise ValueError('Invalid native Gauss sample identity')
            weights=W[:,ids//3]
        else:
            a,b=surface['offsets'][i:i+2]
            weights=hydro_weights(r[:,1:4],r[:,4:7],surface['triangles_m'][a:b])
        frames.append(contact_array(points_world_m=r[:,1:4],force_on_sensor_world_N=r[:,4:7],
            normals_world=r[:,9:12],allocation_weights=weights,taxel_points_world_m=taxels,
            origin_world_m=np.zeros(3),basis_world=np.eye(3),semantics='native'))
    if not frames:
        raise ValueError('Empty episode')
    names=('force_uvn_N','moment_at_taxel_uvn_Nm','contact_friction_uvn_N','surface_normal_force_uvn_N',
           'contact_mask','valid','outside_force_uvn_N','outside_moment_about_origin_uvn_Nm','source_wrench_uvn')
    arrays={name:np.asarray([getattr(f,name) for f in frames]) for name in names}
    arrays.update(time_s=t,interval_start_s=st['time_s'],taxel_uv_m=UV,taxel_points_world_m=taxels,
                  basis_world=np.eye(3),origin_world_m=np.zeros(3))
    arrays['interval_end_s']=st['time_s']+float(cfg['scenario']['dt_s'])
    if 'native_tool_witness_moment_on_sensor_Nm' in st:
        arrays['source_tool_witness_moment_Nm']=st['native_tool_witness_moment_on_sensor_Nm']
    return publish_episode(arrays,cfg,raw,output,method,
        'material reference subtriangle area fractions' if method=='flex' else 'native contact-face projected area fractions')
