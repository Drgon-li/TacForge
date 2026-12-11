"""Expose each estimated grasp pad through the same 80 x 3 Episode contract."""
from pathlib import Path

import numpy as np

from benchmark_v4.data.io import file_hash, fingerprint, publish_json
from benchmark_v4.data.sensor_contract import sensor_definition
from .interface import contact_array
from .native import read,load,UV
from .v41_export import publish_episode


def export_native_grasp(capture, output):
    """Keep both native pad wrenches, including contact torques, for free grasps."""
    capture,output=map(Path,(capture,output))
    cfg=read(capture/'capture.json')
    if cfg.get('capture_sha256')!=file_hash(capture/'capture.npz'):
        raise ValueError('Native grasp hash missing or changed')
    source=load(capture/'capture.npz')
    records,offsets=source['native_contact_rows'],source['native_contact_offsets']
    t=source['time_s']
    np.testing.assert_allclose(np.diff(t),.005,rtol=0,atol=1e-10)
    if (records.ndim!=2 or records.shape[1]!=16 or not np.isfinite(records).all()
            or offsets.shape!=(len(t)+1,) or offsets.dtype.kind not in 'iu'
            or offsets[0]!=0 or offsets[-1]!=len(records) or np.any(np.diff(offsets)<0)):
        raise ValueError('Expected native grasp records with full force and torque')
    if not np.isin(records[:,0], [0,1]).all():
        raise ValueError('Native grasp contacts must belong to exactly one pad')
    if 'native_moment_Nm' in source:
        moments = []
        for i,(start,end) in enumerate(zip(offsets[:-1],offsets[1:])):
            contact = records[start:end]
            arm = contact[:,2:5] - source['pose'][i,0,:3]
            moments.append((np.cross(arm,contact[:,5:8]) + contact[:,13:16]).sum(0))
        np.testing.assert_allclose(moments,source['native_moment_Nm'],rtol=1e-10,atol=1e-12)
    local=np.asarray(sensor_definition()['layout']['surface_xyz_m'])
    output.mkdir(parents=True,exist_ok=False)
    receipts=[]
    for side in range(2):
        basis=source['pad_basis_world'][side]
        rows=[]
        for i,(start,end) in enumerate(zip(offsets[:-1],offsets[1:])):
            c=records[start:end];c=c[c[:,0]==side]
            ids=c[:,1].astype(int)
            if not np.array_equal(ids,c[:,1]) or np.any((ids<-1)|(ids>=80)):
                raise ValueError('Invalid native taxel identity')
            if (ids < 0).any() and 'outside_on_ball_N' not in source:
                raise ValueError('Outside-array contacts require an explicit source total')
            origin=source['pose'][i,side+1,:3]
            result=contact_array(points_world_m=c[:,2:5],force_on_sensor_world_N=-c[:,5:8],
                normals_world=c[:,8:11],contact_torques_world_Nm=-c[:,13:16],taxel_ids=ids,
                taxel_points_world_m=local@basis.T+origin,origin_world_m=origin,
                basis_world=basis,semantics='native')
            np.testing.assert_allclose(result.force_uvn_N,-source['native_on_ball_N'][i,side]@basis,
                                       atol=1e-12,rtol=1e-10)
            if 'outside_on_ball_N' in source:
                np.testing.assert_allclose(result.outside_force_uvn_N,
                    -source['outside_on_ball_N'][i,side]@basis,atol=1e-12,rtol=1e-10)
            rows.append({name:getattr(result,name) for name in (
                'force_uvn_N','contact_friction_uvn_N','surface_normal_force_uvn_N',
                'moment_at_taxel_uvn_Nm','source_wrench_uvn','valid','contact_mask',
                'outside_force_uvn_N','outside_moment_about_origin_uvn_Nm')})
        arrays={key:np.asarray([row[key] for row in rows]) for key in rows[0]}
        arrays.update(time_s=t,interval_start_s=t,interval_end_s=t+cfg['dt_s'],taxel_uv_m=UV,
            origin_world_m=source['pose'][:,side+1,:3],basis_world=basis,
            taxel_points_world_m=local@basis.T+source['pose'][:,side+1,None,:3],
            validity_reason=np.full(len(t),'native_solved_contact'))
        allocation = cfg.get('readout_allocation',
            'native point forces in jaw-local spatial taxel cells'
            if cfg.get('pad',{}).get('grasp_flexes') else 'native collider identity')
        receipts.append(publish_episode(arrays,cfg,capture,output/str(side),cfg['method'],
            allocation,semantics='native',
            source_digest=cfg['capture_sha256']))
    publish_json(output/'pair.json',dict(schema='tacforge.v41.pair.1',sides=['0','1'],
        source_uuid=cfg['uuid'],method=cfg['method'],receipts=receipts))
    return receipts


def export_grasp(capture,response,output):
    capture,response,output=map(Path,(capture,response,output))
    cfg=read(capture/'capture.json');report=read(response/'report.json')
    if (report['source_capture_sha256']!=file_hash(capture/'capture.npz')
            or report['source_config_sha256']!=file_hash(capture/'capture.json')
            or report['array_sha256']!=file_hash(response/'array.npz')):
        raise ValueError('Observation lineage changed')
    source,estimate=load(capture/'capture.npz'),load(response/'array.npz')
    if 'query_points_world_m' not in estimate:
        raise ValueError('Re-evaluate this observation with saved patch centroids; do not invent moments')
    np.testing.assert_array_equal(source['time_s'],estimate['time_s'])
    local=np.asarray(sensor_definition()['layout']['surface_xyz_m'])
    output.mkdir(parents=True,exist_ok=False)
    receipts=[]
    for side in range(2):
        basis=source['pad_basis_world'][side]
        rows=[]
        for i in range(len(estimate['time_s'])):
            origin=source['pose'][i,side+1,:3]
            if estimate['valid'][i]:
                ids=np.flatnonzero(estimate['contact_active'][i,side])
                normals = (estimate['contact_normal_world'][i,side,ids] if 'contact_normal_world' in estimate
                           else np.broadcast_to(basis[:,2],(len(ids),3)))
                result=contact_array(points_world_m=estimate['query_points_world_m'][i,side,ids],
                    force_on_sensor_world_N=-estimate['force_on_object_world_N'][i,side,ids],
                    normals_world=normals,taxel_ids=ids,
                    taxel_points_world_m=local@basis.T+origin,origin_world_m=origin,
                    basis_world=basis,semantics='estimated')
                row={name:getattr(result,name) for name in (
                    'force_uvn_N','contact_friction_uvn_N','surface_normal_force_uvn_N',
                    'moment_at_taxel_uvn_Nm','source_wrench_uvn','valid','contact_mask',
                    'outside_force_uvn_N','outside_moment_about_origin_uvn_Nm')}
            else:
                row={name:np.full((80,3),np.nan) for name in (
                    'force_uvn_N','contact_friction_uvn_N','surface_normal_force_uvn_N','moment_at_taxel_uvn_Nm')}
                row.update(source_wrench_uvn=np.full(6,np.nan),valid=np.zeros((80,3),bool),
                    contact_mask=estimate['contact_active'][i,side],outside_force_uvn_N=np.full(3,np.nan),
                    outside_moment_about_origin_uvn_Nm=np.full(3,np.nan))
            rows.append(row)
        arrays={key:np.asarray([row[key] for row in rows]) for key in rows[0]}
        arrays.update(time_s=estimate['time_s'],interval_start_s=estimate['time_s'],
            interval_end_s=estimate['time_s']+cfg['dt_s'],taxel_uv_m=UV,
            origin_world_m=source['pose'][:,side+1,:3],basis_world=basis,
            taxel_points_world_m=local@basis.T+source['pose'][:,side+1,None,:3],
            validity_reason=estimate['status'])
        metadata=publish_episode(arrays,cfg|{'observation_assumptions':report},capture,output/str(side),
            report['response'],'one SDF centroid per active taxel',semantics='estimated',
            coupling_mode='observation_only',source_digest=fingerprint({
                'capture':report['source_capture_sha256'],'observation':report['array_sha256']}))
        receipts.append(metadata)
    publish_json(output/'pair.json',dict(schema='tacforge.v41.pair.1',sides=['0','1'],
        source_uuid=cfg['uuid'],method=report['response'],receipts=receipts))
    return receipts
