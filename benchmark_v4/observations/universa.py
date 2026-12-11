"""Universa80 SDF normal response and CAD-derived finite-layer compliance.

Observation-only, parent actual poses/velocities, no dynamics feedback. Query
positions are on original CAD, not the spherical proxy or its display markers.
"""
from dataclasses import asdict
import io,json,time,uuid
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse import csr_matrix
from benchmark_v4.data.sensor_contract import sensor_definition
from benchmark_v4.data.sensor_asset import mesh_triangles
from benchmark_v4.data.universa_geometry import cad_intervals,volume_mesh
from benchmark_v4.data.io import file_hash,publish_json,publish_bytes
from benchmark_v4.observations.material import Material

def surface_quadrature(nu=128,nv=160):
    """Projected-area tensor Gauss rule; exact CAD height at every query.

    A projected lattice avoids double counting overlapping projected CAD facets
    near fillets. No non-contact area is discarded or support rescaled.
    """
    bounds=np.asarray(sensor_definition()['layout']['active_bounds_uv_m'])
    duv=(bounds[1]-bounds[0])/[nu,nv]
    axes=[bounds[0,j]+(np.arange(n)+.5)*duv[j] for j,n in enumerate((nu,nv))]
    uv=np.stack(np.meshgrid(*axes,indexing='ij'),-1).reshape(-1,2)
    offset=np.array([[i,j] for i in (-1,1) for j in (-1,1)])*duv/(2*np.sqrt(3))
    uv=(uv[:,None,:]+offset).reshape(-1,2)
    env=cad_intervals(uv)
    if not np.isfinite(env).all():raise ValueError('CAD surface quadrature query invalid')
    points=np.c_[uv,env[:,1]]
    area=np.full(len(points),np.prod(duv)/4)
    h=env[:,1]-env[:,0]
    if not (h>0).all():raise ValueError('invalid local CAD thickness')
    return points,area,h,np.empty((0,3,3))

def build_kernel(output, bond_stiffness_N_m3=None):
    from benchmark_v4.observations.elastic import build
    g=volume_mesh(.001,3)
    result=build(material=Material(thickness_m=.002),mesh=g,bond_stiffness_N_m3=bond_stiffness_N_m3)
    result.update(sensor_id=np.asarray('universa80'),asset_sha256=np.asarray(sensor_definition()['meshes']['silicone']['sha256']),
                  geometry_representation=np.asarray(g['representation']),spacing_m=np.asarray(g['spacing_m']),
                  surface_centroid_error_max_m=np.asarray(g['surface_centroid_error_max_m']))
    buffer=io.BytesIO();np.savez_compressed(buffer,**result);publish_bytes(output,buffer.getvalue())
    return dict(output=str(output),sensor_id='universa80',unit='m/N',surface_patches=len(result['uv_m']),
                precompute_s=float(result['precompute_s']),bytes=Path(output).stat().st_size,
                boundary=str(result['support_mode']),coupling_mode='observation_only',physics_steps=0)

def generate(raw,out,kernel_path,device='cuda:0'):
    import warp as wp
    from benchmark_v4.observations.batch_query import geometry_query
    from benchmark_v4.observations.elastic import load_assignment
    from benchmark_v4.data.sequence import SequenceWriter
    from benchmark_v4.readout.spatial import METHODS,weights,local_config
    raw,out=Path(raw),Path(out)
    cfg=json.loads((raw/'config.json').read_text())
    if cfg.get('sensor_id')!='universa80' or cfg['method']!='isaac_spring_balls':raise ValueError('requires actual Universa80 spring parent')
    if json.loads((raw/'COMPLETE.json').read_text())['status']!='CAPTURE_COMPLETE':raise ValueError('diagnostic prefix cannot become complete observation demo')
    if not all(file_hash(raw/p)==h for p,h in json.loads((raw/'hashes.json').read_text())['files'].items()):raise ValueError('source raw checksum failed')
    out.mkdir(parents=True,exist_ok=False)
    st=dict(np.load(raw/'native/state.npz'));scene=json.loads((raw/'scene.json').read_text());ref=dict(np.load(raw/'native/reference.npz'))
    kernel=dict(np.load(kernel_path));definition=sensor_definition()
    if str(kernel['sensor_id'])!='universa80' or str(kernel['asset_sha256'])!=definition['meshes']['silicone']['sha256']:raise ValueError('wrong kernel geometry')
    points,area,thickness,tri=surface_quadrature();mat=Material(thickness_m=.002)
    ts=st['time_s'];uv=ref['taxel_uv_m'];body=scene['indenter_body'];poses=st['body_q'][:,body];vel=st['body_qd'][:,body]
    rot=Rotation.from_quat(poses[:,3:]).as_matrix()
    wp.init();wp.set_device(device);q=geometry_query(cfg['scenario'],device=device)
    assignment=load_assignment(points[:,:2],kernel['triangle_uv_m'])
    W={m:csr_matrix(weights(points[:,:2],uv,local_config(m,uv))[0]) for m in METHODS}
    U={m:csr_matrix(weights(uv,kernel['uv_m'],local_config(m,uv))[0]) for m in METHODS}
    uid=str(uuid.uuid4());meta=dict(uuid=uid,parent_uuid=cfg['uuid'],parent_raw=str(raw),parent_hashes_sha256=file_hash(raw/'hashes.json'),
        sensor_id='universa80',coupling_mode='observation_only',new_physical_steps=0,native_hz=200,device=device,
        runtime_diagnostic_only=cfg.get('runtime_diagnostic_only',False),material=asdict(mat),
        response_law='axis_pressure_Pa=max(0,E/local_CAD_thickness*(depth+tau*actual_inward_velocity)); only valid depth>0',
        force_integration='axis pressure times projected quadrature area; no force feedback',
        geometry='exact vertical CAD surface queries on 128x160 cells, 2x2 Gauss points per cell, declared 20x25mm footprint',
        depth='distance travelled along -sensor n to exit actual indenter; signed Euclidean distance separately saved',
        pressure_semantics='estimated sensor-axis pressure per projected area, not solver reaction or local normal stress',
        indenter_query='analytic primitive union from raw scenario.indenter_parts; CSG distance and normal-axis depth separate' if cfg['scenario'].get('indenter_parts') else 'inherited single-head mesh/radius query',
        head_key=cfg['scenario'].get('head_key','flat'),scenario=cfg['scenario'],
        kernel_sha256=file_hash(kernel_path),kernel_semantics='quasistatic linear FE; CAD-envelope approximation; not dynamic FEM or free rebound')
    from benchmark_v4.paths import ROOT
    meta['producer_source_sha256']={name:file_hash(ROOT/name) for name in (
        'observations/universa.py','observations/query.py','observations/batch_query.py','observations/universa_query.py','data/universa_heads.py',
        'observations/elastic.py','observations/material.py','data/universa_geometry.py',
        'data/codec.py','data/sequence.py','readout/spatial.py')}
    meta.update(contact_backend=cfg['contact_backend']+'; recorded actual parent geometry',
                response_models=['SDF local normal penalty response','CAD-derived finite-layer linear compliance'],
                array_readout='four inherited spatial mappings; separate force distribution and displacement interpolation',
                sensor_output_semantics=dict(sdf='estimated sensor-axis force N and axis pressure Pa',elastic='estimated normal displacement m'))
    seq=SequenceWriter(out/'raw',dict(query_world_m=points,quadrature_projected_area_m2=area,local_thickness_m=thickness,source_surface_triangles_m=tri,taxel_uv_m=uv),meta)
    tracks={m:[] for m in METHODS};disps={m:[] for m in METHODS};loads=[];fields=[];times=[];valid_all=True
    for start in range(0,len(ts),40):
        block=[]
        for i in range(start,min(start+40,len(ts))):
            begin=time.perf_counter();r=q.evaluate(points,poses[i,:3],rot[i]);velocity=vel[i,:3]+np.cross(vel[i,3:],r['closest_world_m']-poses[i,:3]);speed=-velocity[:,2]
            valid=r['valid']&np.isfinite(speed);pressure=np.full(len(area),np.nan);pressure[valid]=0;active=valid&(r['depth_m']>0)
            kp=mat.young_pa/thickness
            pressure[active]=np.maximum(0,kp[active]*(r['depth_m'][active]+mat.response_tau_s*speed[active]));f=pressure*area
            valid_all &= bool(valid.all())
            if not valid.all():raise ValueError('invalid query kept diagnostic; no conversion to zero load')
            load=np.bincount(assignment,weights=f,minlength=len(kernel['uv_m']));disp=kernel['H_m_per_N']@load
            np.testing.assert_allclose(load.sum(),f.sum(),atol=1e-12,rtol=1e-12)
            loads.append(load);fields.append(disp)
            for m in METHODS:tracks[m].append(np.asarray(W[m].T@f).ravel());disps[m].append(np.asarray(U[m]@disp).ravel())
            block.append(dict(time_s=ts[i],**r,inward_speed_mps=speed,estimated_pressure_Pa=pressure,estimated_axis_force_N=f))
            times.append(time.perf_counter()-begin)
        seq.append({k:np.asarray([r[k] for r in block]) for k in block[0]})
        print(json.dumps(dict(observation_frame=min(start+40,len(ts)),total=len(ts))),flush=True)
    seq.finish()
    def save(name,arrays):
        b=io.BytesIO();np.savez_compressed(b,**arrays);publish_bytes(out/(name+'.npz'),b.getvalue())
    save('response_layers',dict(time_s=ts,triangle_load_N=np.asarray(loads),estimated_displacement_m=np.asarray(fields),kernel_uv_m=kernel['uv_m']))
    catalog=[]
    for m in METHODS:
        for suffix,values,unit,semantic in [('force',tracks[m],'N','estimated_sdf_axis_penalty_force'),('displacement',disps[m],'m','estimated_quasistatic_elastic_displacement')]:
            name=m+'_'+suffix;values=np.asarray(values);save(name,dict(time_s=ts,values=values,valid=np.isfinite(values),taxel_uv_m=uv))
            catalog.append(dict(name=name,path=name+'.npz',unit=unit,semantic=semantic,sha256=file_hash(out/(name+'.npz'))))
    publish_json(out/'tracks.json',dict(**meta,tracks=catalog))
    report=dict(**meta,complete=True,all_queries_valid=valid_all,samples=len(ts),query_points=len(points),projected_area_m2=float(area.sum()),
        readout_p50_p95_s=np.percentile(times,[50,95]).tolist(),max_estimated_total_force_N=float(np.max(np.sum(loads,axis=1))),
        max_estimated_displacement_m=float(np.max(fields)),physical_acceptance=False)
    publish_json(out/'report.json',report);return report
