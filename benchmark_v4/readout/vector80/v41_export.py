"""Publish immutable V4.1 discrete contact-array episodes with retained moments."""
from io import BytesIO
from pathlib import Path

import numpy as np

from benchmark_v4.data.io import file_hash, publish_bytes, publish_json
from benchmark_v4.data.sensor_contract import sensor_definition
from .interface import contact_array, causal_window
from .native import load, read, UV


def export_discrete(raw, output):
    raw, output = Path(raw), Path(output)
    cfg = read(raw/'config.json')
    if read(raw/'COMPLETE.json')['status'] != 'CAPTURE_COMPLETE':
        raise ValueError('A complete immutable physical trajectory is required')
    for relative, expected in read(raw/'hashes.json')['files'].items():
        if file_hash(raw/relative) != expected:
            raise ValueError('Changed raw input: '+relative)
    method = cfg.get('method',cfg.get('sensor',{}).get('method','')).removeprefix('isaac_')
    if method not in ('rigid','spring_balls'):
        raise ValueError('Use material-area operators for continuum; point identity is discrete only')
    np.testing.assert_array_equal(load(raw/'native/reference.npz')['taxel_uv_m'],UV)
    state, contacts = load(raw/'native/state.npz'), load(raw/'native/contacts.npz')
    time_s, records, offsets = state['time_s'], contacts['records'], contacts['offsets']
    if (offsets.shape != (len(time_s)+1,) or offsets[0] != 0 or offsets[-1] != len(records)
            or np.any(np.diff(offsets)<0) or offsets.dtype.kind not in 'iu'
            or not np.isfinite(records).all()):
        raise ValueError('Invalid native contact records or ragged offsets')
    np.testing.assert_allclose(np.diff(time_s),.005,atol=1e-9,rtol=0)
    columns = records.shape[1]
    if columns not in (22,31,32):
        raise ValueError('Unsupported native discrete contact schema')
    normal_slice = slice(12,15) if columns==22 else slice(19,22)
    taxels = np.asarray(sensor_definition()['layout']['surface_xyz_m'])
    frames=[]
    for start,end in zip(offsets[:-1],offsets[1:]):
        c=records[start:end]
        ids=c[:,0].astype(int)
        if not np.array_equal(ids,c[:,0]):
            raise ValueError('Non-integral taxel identity')
        frames.append(contact_array(points_world_m=c[:,1:4],force_on_sensor_world_N=c[:,4:7],
            contact_torques_world_Nm=c[:,7:10],normals_world=c[:,normal_slice],taxel_ids=ids,
            taxel_points_world_m=taxels,origin_world_m=np.zeros(3),basis_world=np.eye(3),semantics='native'))
    if not frames:
        raise ValueError('Empty episode is not a no-contact trajectory')
    names=('force_uvn_N','moment_at_taxel_uvn_Nm','contact_friction_uvn_N','surface_normal_force_uvn_N',
           'contact_mask','valid','outside_force_uvn_N','outside_moment_about_origin_uvn_Nm','source_wrench_uvn')
    arrays={name:np.asarray([getattr(f,name) for f in frames]) for name in names}
    if 'force_uvn_N' in state:
        np.testing.assert_allclose(arrays['force_uvn_N'],state['force_uvn_N'],atol=1e-10,rtol=1e-10)
    arrays.update(time_s=time_s,interval_start_s=time_s,
                  interval_end_s=time_s+float(cfg.get('physics_dt_s',cfg.get('scenario',{}).get('dt_s',.0001))),
                  taxel_uv_m=UV,taxel_points_world_m=taxels,
                  basis_world=np.eye(3),origin_world_m=np.zeros(3))
    return publish_episode(arrays,cfg,raw,output,method,
        'native collider identity')


def publish_episode(arrays,cfg,raw,output,method,allocation,*,semantics='native',
                    coupling_mode='source_dynamic',source_digest=None):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    buffer=BytesIO()
    np.savez_compressed(buffer,**arrays)
    publish_bytes(output/'array.npz',buffer.getvalue())
    meta=dict(schema='tacforge.v41.array.1',method=method,channels=80,components=['F_u','F_v','F_n'],
        force_units='N',moment_units='N*m',force_side='on_sensor',compression_sign='negative_F_n',
        plane_shear='force_uvn_N[..., :2]',local_surface_friction='contact_friction_uvn_N' if 'contact_friction_uvn_N' in arrays else None,
        semantics=semantics,coupling_mode=coupling_mode,raw_hz=200,model_hz=100,window_frames=20,
        window_span_s=.19,source_uuid=cfg['uuid'],source_hashes_sha256=source_digest or file_hash(raw/'hashes.json'),
        source_profile=cfg.get('sensor_profile',cfg.get('fixture_profile')),allocation=allocation,
        source_sample_phase=cfg.get('sample_phase',cfg.get('state_snapshot','unspecified_in_source')),
        time_s_semantics='source contact/state timestamp, not render time; interval fields retained separately',
        basis_world_semantics='columns are sensor u,v,outward n axes',
        native_precision_claim=('source-conservative readout; physical accuracy not calibrated' if semantics=='native'
                                else 'estimated force; physical accuracy not calibrated'),
        observation_assumptions=cfg.get('observation_assumptions'),
        array_sha256=file_hash(output/'array.npz'))
    publish_json(output/'metadata.json',meta)
    return meta


def validate_force_series(t, force, valid):
    if (t.ndim!=1 or not len(t) or not np.isfinite(t).all()
            or not np.allclose(np.diff(t),.005,atol=1e-9,rtol=0)
            or force.shape!=(len(t),80,3) or valid.shape!=force.shape
            or valid.dtype!=np.bool_ or np.any(valid & ~np.isfinite(force))):
        raise ValueError('Invalid native 200 Hz, Universa80 force or validity array')


def export_observation(folder, output):
    """Export a hash-verified single-pad SDF / finite-layer replay in its native time base."""
    from benchmark_v4.data.io import fingerprint
    folder=Path(folder)
    metrics=read(folder/'metrics.json')
    source=folder/'vectors.npz'
    if (metrics.get('method') not in ('sdf','elastic') or metrics.get('force_semantics')!='estimated'
            or metrics.get('coupling_mode')!='observation_only'
            or metrics.get('vectors_sha256')!=file_hash(source)):
        raise ValueError('Expected a verified observation-only SDF or elastic replay')
    a=load(source,'time_s','force_uvn_N','valid','taxel_uv_m','sensor_basis_world',
           'step_start_s','step_end_s','estimated_yaw_moment_Nm','outside_array_uvn_N')
    validate_force_series(a['time_s'],a['force_uvn_N'],a['valid'])
    np.testing.assert_array_equal(a['taxel_uv_m'],UV)
    np.testing.assert_allclose(a['sensor_basis_world'],np.eye(3),atol=1e-10,rtol=0)
    np.testing.assert_array_equal(a['step_start_s'],a['time_s'])
    if (a['step_end_s'].shape!=a['time_s'].shape or not np.isfinite(a['step_end_s']).all()
            or np.any(a['step_end_s']<=a['time_s']) or metrics['frames']!=len(a['time_s'])):
        raise ValueError('Invalid observation interval or frame count')
    a['basis_world']=a.pop('sensor_basis_world')
    a['interval_start_s']=a.pop('step_start_s')
    a['interval_end_s']=a.pop('step_end_s')
    a['outside_force_uvn_N']=a.pop('outside_array_uvn_N')
    link=dict(parent_uuid=metrics['parent_uuid'],parent_hashes_sha256=metrics['parent_hashes_sha256'],
              metrics_sha256=file_hash(folder/'metrics.json'),vectors_sha256=metrics['vectors_sha256'])
    cfg=dict(uuid=metrics['parent_uuid'],observation_assumptions=link,
             sample_phase='archived observation timestamp at start of recorded step')
    return publish_episode(a,cfg,folder,output,metrics['method'],'estimated force on the fixed CAD taxels',
                           semantics='estimated',coupling_mode='observation_only',source_digest=fingerprint(link))


class Episode:
    """One fixed-phase 100 Hz causal window per item; original arrays stay 200 Hz."""
    def __init__(self, path):
        path=Path(path)
        self.metadata=read(path/'metadata.json')
        if self.metadata['schema']!='tacforge.v41.array.1' or file_hash(path/'array.npz')!=self.metadata['array_sha256']:
            raise ValueError('Unsupported or changed V4.1 episode')
        contract = dict(channels=80,components=['F_u','F_v','F_n'],force_units='N',
                        moment_units='N*m',force_side='on_sensor',compression_sign='negative_F_n',raw_hz=200,
                        model_hz=100,window_frames=20,window_span_s=.19)
        if any(self.metadata.get(key)!=value for key,value in contract.items()):
            raise ValueError('Episode units, layout, action side or time contract differ from V4.1')
        if self.metadata.get('semantics') not in ('native','estimated'):
            raise ValueError('Unknown force provenance')
        self.arrays=load(path/'array.npz')
        np.testing.assert_array_equal(self.arrays['taxel_uv_m'],UV)
        validate_force_series(self.arrays['time_s'],self.arrays['force_uvn_N'],self.arrays['valid'])

    def __len__(self):
        return max(0,(len(self.arrays['time_s'])+1)//2-19)

    def __getitem__(self,index):
        if not isinstance(index,(int,np.integer)) or not 0<=index<len(self):
            raise IndexError(index)
        end=38+2*index
        window=causal_window(self.arrays['time_s'],self.arrays['force_uvn_N'],self.arrays['valid'],end_index=end)
        ids=np.arange(end-38,end+1,2)
        for key in ('contact_friction_uvn_N','surface_normal_force_uvn_N',
                    'moment_at_taxel_uvn_Nm','outside_force_uvn_N',
                    'outside_moment_about_origin_uvn_Nm','source_wrench_uvn',
                    'contact_mask','interval_start_s','interval_end_s','estimated_yaw_moment_Nm'):
            if key in self.arrays:
                window[key]=self.arrays[key][ids]
        window['semantics']=self.metadata['semantics']
        window['source_uuid']=self.metadata['source_uuid']
        return window
