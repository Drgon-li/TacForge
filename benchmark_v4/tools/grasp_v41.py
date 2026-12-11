"""Evaluate SDF/elastic shear estimates on existing grasp raw without new physics."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from benchmark_v4.data.io import file_hash, publish_bytes, publish_json
from benchmark_v4.observations.grasp_patch import estimate_grasp
from benchmark_v4.paths import owned_output


def run(capture, output, response, *, use_floor_wrench=False, slip_law='saturated', normal_model='pad'):
    config=json.loads((capture/'capture.json').read_text())
    with np.load(capture/'capture.npz',allow_pickle=False) as archive:
        data={k:archive[k] for k in archive.files}
    t=data['time_s']
    np.testing.assert_allclose(np.diff(t),.005,atol=1e-10,rtol=0)
    arrays,metadata=estimate_grasp(data,config,response,use_floor_wrench=use_floor_wrench,
                                  slip_law=slip_law,normal_model=normal_model)
    hold=(t>=config['hold_s'][0])&(t<config['hold_s'][1])
    valid_hold=hold&arrays['valid']
    differences=None
    support=None
    if valid_hold.any():
        estimated=arrays['force_on_object_world_N'][valid_hold].sum((1,2))
        native=data['native_on_ball_N'][valid_hold].sum((1,2))
        differences=np.max(abs(estimated-native),axis=0).tolist()
        support=float(estimated[:,2].mean())
    statuses,counts=np.unique(arrays['status'],return_counts=True)
    report=dict(**metadata,source_uuid=config['uuid'],new_physics_steps=0,
        source_capture_sha256=file_hash(capture/'capture.npz'),source_config_sha256=file_hash(capture/'capture.json'),
        frames=len(t),hold_frames=int(hold.sum()),valid_hold_frames=int(valid_hold.sum()),
        statuses=dict(zip(statuses,counts.tolist())),hold_total_upward_N=support,
        hold_total_difference_from_native_max_N=differences,
        accuracy_scope='aggregate comparison is conditioned on source acceleration; not independent spatial GT',
        observation_p50_p95_ms=(1000*np.quantile(arrays['timing_s'][:,2],[.5,.95])).tolist(),
        initialization_s=float(arrays['initialization_s']),physical_calibration_accepted=False,
        candidate_hold_engineering_pass=bool(hold.any() and arrays['valid'][hold].all()))
    if 'external_on_ball_world_wrench' in data:
        external=data['external_on_ball_world_wrench']
        native_force=data['native_on_ball_N'].sum((1,2))
        expected_force=config['mass_kg']*(data['obj_acc'][:,:3]+[0,0,config['gravity_mps2']])-external[:,:3]
        expected_moment=.4*config['mass_kg']*config['radius_m']**2*data['obj_acc'][:,3:]-external[:,3:]
        if use_floor_wrench:
            floor=data['floor_on_ball_world_wrench']
            expected_force-=floor[:,:3]
            expected_moment-=floor[:,3:]
            supported=np.linalg.norm(floor[:,:3],axis=1)>1e-5
            independent=np.column_stack((native_force-expected_force,data['native_moment_Nm']-expected_moment))
            report.update(floor_supported_frames=int(supported.sum()),
                valid_floor_supported_frames=int((supported&arrays['valid']).sum()),
                native_full_balance_max_N=np.max(abs(independent[:,:3]),axis=0).tolist(),
                native_full_balance_max_Nm=np.max(abs(independent[:,3:]),axis=0).tolist())
        report['native_hold_balance_max_N']=np.max(abs(native_force[hold]-expected_force[hold]),axis=0).tolist()
        report['native_hold_balance_max_Nm']=np.max(abs(data['native_moment_Nm'][hold]-expected_moment[hold]),axis=0).tolist()
        report['peak_external_torque_Nm']=np.max(abs(external[:,3:]),axis=0).tolist()
        report['peak_hold_angular_speed_rad_s']=float(np.max(np.linalg.norm(data['twist'][hold,0,3:],axis=1)))
    output.mkdir(parents=True,exist_ok=False)
    payload=BytesIO()
    np.savez_compressed(payload,**arrays)
    publish_bytes(output/'array.npz',payload.getvalue())
    report['array_sha256']=file_hash(output/'array.npz')
    publish_json(output/'report.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--response',choices=('sdf','elastic'),required=True)
    p.add_argument('--use-floor-wrench',action='store_true')
    p.add_argument('--slip-law',choices=('saturated','dissipative'),default='saturated')
    p.add_argument('--normal-model',choices=('pad','sphere','spring_spheres'),default='pad')
    a=p.parse_args()
    print(json.dumps(run(a.capture,owned_output(a.output),a.response,use_floor_wrench=a.use_floor_wrench,
                         slip_law=a.slip_law,normal_model=a.normal_model),indent=2))
