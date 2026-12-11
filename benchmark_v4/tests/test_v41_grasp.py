"""Bilateral frame, torque retention, and shared mechanical-profile checks."""
import json

import numpy as np
import pytest

from benchmark_v4.data.io import file_hash
from benchmark_v4.data.sensor_contract import sensor_definition
from benchmark_v4.physics.sdf_grasp_fixture import BASES
from benchmark_v4.readout.vector80.grasp_v41 import export_native_grasp
from benchmark_v4.readout.vector80.v41_export import Episode


def test_native_grasp_keeps_both_frames_and_contact_couples(tmp_path):
    capture=tmp_path/'capture';capture.mkdir()
    local=np.asarray(sensor_definition()['layout']['surface_xyz_m'])
    time=np.arange(40)*.005
    pose=np.zeros((40,3,7));pose[:,:,6]=1
    pose[:,1,:3]=[-.01,0,.02];pose[:,2,:3]=[.01,0,.02]
    native=np.zeros((40,2,80,3));rows=[]
    wanted=np.array([.01,-.02,-.05]);couple=np.array([1e-5,2e-5,3e-5])
    for i in range(40):
        for side in range(2):
            point=pose[i,side+1,:3]+BASES[side]@(local[0]+[.0001,0,0])
            force=-BASES[side]@wanted
            native[i,side,0]=force
            rows.append(np.r_[side,0,point,force,BASES[side,:,2],-.00001,.05,-BASES[side]@couple])
    np.savez_compressed(capture/'capture.npz',time_s=time,pose=pose,native_on_ball_N=native,
        native_contact_rows=np.asarray(rows),native_contact_offsets=np.arange(0,81,2),pad_basis_world=BASES)
    cfg=dict(uuid='synthetic-frame-test',method='isaac_rigid',dt_s=.0001,
             capture_sha256=file_hash(capture/'capture.npz'),sample_phase='synthetic unit test')
    (capture/'capture.json').write_text(json.dumps(cfg))
    export_native_grasp(capture,tmp_path/'pair')
    for side in range(2):
        episode=Episode(tmp_path/'pair'/str(side))
        assert episode[0]['force_uvn_N'].shape==(20,80,3)
        np.testing.assert_allclose(episode.arrays['force_uvn_N'][:,0],np.broadcast_to(wanted,(40,3)))
        expected=couple+np.cross([.0001,0,0],wanted)
        np.testing.assert_allclose(episode.arrays['moment_at_taxel_uvn_Nm'][:,0],np.broadcast_to(expected,(40,3)),atol=1e-15)
        assert episode.metadata['semantics']=='native'


def test_floor_conditioned_grasp_requires_load_and_preserves_no_contact(monkeypatch):
    from benchmark_v4.observations import grasp_patch

    monkeypatch.setattr(grasp_patch,'prepare_geometry',lambda: (
        np.empty((0,3)),np.empty(0),np.empty(0,dtype=int)))
    pose = np.zeros((1,3,7))
    pose[0,0,2] = .008
    support = np.array([[0.,0.,.0981,0.,0.,0.]])
    data = dict(time_s=[0.],pad_basis_world=BASES,pose=pose,twist=np.zeros((1,3,6)),
                obj_acc=np.zeros((1,6)),clamp_N=np.zeros((1,2)))
    config = dict(mass_kg=.010,radius_m=.008,native_mu=.5,gravity_mps2=9.81)
    legacy,_ = grasp_patch.estimate_grasp(data,config)
    assert legacy['status'][0]=='floor_supported_unsupported'
    with pytest.raises(ValueError,match='native floor wrench'):
        grasp_patch.estimate_grasp(data,config,use_floor_wrench=True)
    data.update(floor_on_ball_world_wrench=support,floor_on_ball_N=support[:,:3])
    estimate,_ = grasp_patch.estimate_grasp(data,config,use_floor_wrench=True)
    assert estimate['valid'][0] and estimate['status'][0]=='no_contact'
    np.testing.assert_array_equal(estimate['force_on_object_world_N'],0.)
    support[0,4] = 1e-5
    inconsistent,_ = grasp_patch.estimate_grasp(data,config,use_floor_wrench=True)
    assert not inconsistent['valid'][0]
    assert np.isnan(inconsistent['force_on_object_world_N']).all()


def test_dissipative_slip_preserves_direction_and_capacity():
    from benchmark_v4.observations.friction_patch import infer_patch

    patch = dict(points_world_m=[[0.,0.,0.]],normals_world=[[0.,0.,1.]],normal_force_N=[1.],
                 relative_velocity_world_mps=[[.001,0.,0.]],wrench_origin_world_m=[0.,0.,0.],
                 target_source='independent synthetic external load')
    target = np.array([-.20,0.,1.,0.,0.,0.])
    assert not infer_patch(**patch,required_contact_wrench=target).valid
    result = infer_patch(**patch,required_contact_wrench=target,slip_law='dissipative')
    assert result.valid
    np.testing.assert_allclose(result.friction_on_object_world_N,[[-.20,0.,0.]])
    for rejected in (.20,-.60):
        target[0] = rejected
        result = infer_patch(**patch,required_contact_wrench=target,slip_law='dissipative')
        assert not result.valid and np.isnan(result.force_on_object_world_N).all()


def test_joint_grasp_balance_preserves_jaw_load_and_friction_cone():
    from benchmark_v4.observations.friction_patch import infer_axial_patch

    axes = np.array([[1.,0.,0.],[-1.,0.,0.]])
    patch = dict(points=-axes*.008,normals=axes,normal_prior=np.array([.2,.2]),
                 velocity=np.zeros((2,3)),origin=np.zeros(3),pad_axes=axes,
                 sides=np.arange(2),axial_target=np.array([.2,.2]),radius=.008,mu=.5,compliance=None)
    result = infer_axial_patch(**patch,target=np.array([0.,0.,.10,0.,0.,0.]))
    assert result.valid
    np.testing.assert_allclose(result.force_on_object_world_N,[[.2,0.,.05],[-.2,0.,.05]],atol=1e-10)
    assert not infer_axial_patch(**patch,target=np.array([0.,0.,.30,0.,0.,0.])).valid
