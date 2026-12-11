import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from benchmark_v4.physics.friction_profiles import spring_sensor
from benchmark_v4.readout.vector80.interface import contact_array, causal_window
from benchmark_v4.observations.friction_patch import infer_patch


def test_spring_capacity_and_no_mutation():
    original = dict(method='spring_balls', mechanics=dict(mass_kg=.0002, armature_kg=.0005,
                    k_n_m=350., c_ns_m=.67, travel_range_m=[-.0008,.00005]), contact={})
    new = spring_sensor(original)
    assert original['mechanics']['k_n_m'] == 350.
    assert new['v41_profile']['nominal_spring_capacity_N'] == 20.
    np.testing.assert_allclose(new['mechanics']['c_ns_m'], 2*.85*np.sqrt(25000*.0007))
    assert new['v41_profile']['expected_geom_solref'] == [.0006,1.]


def test_wrench_conservation_local_friction_and_rotation():
    rng = np.random.default_rng(42)
    p, f, n, taxels = [rng.normal(size=(k,3)) for k in (47,47,47,80)]
    n /= np.linalg.norm(n,axis=1)[:,None]
    ids = rng.integers(-1,80,47)
    origin = np.array([.1,.2,.3])
    torque = rng.normal(size=(47,3))
    args = dict(points_world_m=p, force_on_sensor_world_N=f, normals_world=n, taxel_ids=ids,
                taxel_points_world_m=taxels, origin_world_m=origin, basis_world=np.eye(3),
                contact_torques_world_Nm=torque, semantics='native')
    a = contact_array(**args)
    np.testing.assert_allclose(a.force_uvn_N, a.contact_friction_uvn_N+a.surface_normal_force_uvn_N,atol=1e-12)
    R = Rotation.from_euler('xyz',[.2,.3,.7]).as_matrix()
    b = contact_array(**(args | dict(points_world_m=p@R.T,force_on_sensor_world_N=f@R.T,
        normals_world=n@R.T,taxel_points_world_m=taxels@R.T, origin_world_m=origin@R.T,
        basis_world=R,contact_torques_world_Nm=torque@R.T)))
    np.testing.assert_allclose(a.force_uvn_N,b.force_uvn_N,atol=1e-12)
    np.testing.assert_allclose(a.moment_at_taxel_uvn_Nm,b.moment_at_taxel_uvn_Nm,atol=1e-12)


def test_pure_torsion_survives_zero_net_force():
    p = np.array([[-.001,0,0],[.001,0,0]])
    f = np.array([[0,-1.,0],[0,1.,0]])
    a = contact_array(points_world_m=p,force_on_sensor_world_N=f,normals_world=[[0,0,1]]*2,
        taxel_ids=[0,0],taxel_points_world_m=np.zeros((80,3)),origin_world_m=np.zeros(3),
        basis_world=np.eye(3),semantics='native')
    np.testing.assert_allclose(a.force_uvn_N,0.)
    assert a.moment_at_taxel_uvn_Nm[0,2] == .002


def test_causal_window_and_invalid_history():
    t = np.arange(60)*.005
    f = np.broadcast_to(np.arange(60)[:,None,None],(60,80,3)).astype(float).copy()
    valid = np.ones(f.shape,bool)
    w = causal_window(t,f,valid,end_index=40)
    np.testing.assert_array_equal(w['force_uvn_N'][:,0,0],np.arange(2,41,2))
    assert w['time_s'][-1]-w['time_s'][0] == pytest.approx(.19)
    with pytest.raises(ValueError):
        causal_window(t,f,valid,end_index=37)
    with pytest.raises(ValueError):
        causal_window(t,f,valid,end_index=20)
    f[40,0,0] = np.nan
    with pytest.raises(ValueError):
        causal_window(t,f,valid,end_index=40)


def patch_args():
    return dict(points_world_m=[[-.003,0,0],[.003,0,0]],normals_world=[[0,0,1]]*2,
                normal_force_N=[1.,1.],relative_velocity_world_mps=np.zeros((2,3)),
                required_contact_wrench=[0,.4,2.,0,0,0],wrench_origin_world_m=np.zeros(3),
                target_source='analytic known external loading')


def test_static_load_changes_without_motion_and_capacity_failure():
    a = infer_patch(**patch_args())
    assert a.valid and a.status == 'sticking'
    np.testing.assert_allclose(a.force_on_object_world_N,[[0,.2,1.]]*2,atol=1e-12)
    b = infer_patch(**(patch_args() | dict(required_contact_wrench=[0,.8,2,0,0,0])))
    assert b.valid
    np.testing.assert_allclose(b.friction_on_object_world_N[:,1],.4,atol=1e-12)
    c = infer_patch(**(patch_args() | dict(required_contact_wrench=[0,1.1,2,0,0,0])))
    assert not c.valid and np.isnan(c.force_on_object_world_N).all()


def test_rotation_has_opposing_local_slip_despite_stationary_center():
    args = patch_args() | dict(relative_velocity_world_mps=[[0,-.01,0],[0,.01,0]],
                              required_contact_wrench=[0,0,2,0,0,-.003])
    a = infer_patch(**args)
    assert a.valid and a.sliding.all()
    np.testing.assert_allclose(a.friction_on_object_world_N,[[0,.5,0],[0,-.5,0]])


def test_compliance_weights_static_force_distribution():
    args = patch_args() | dict(points_world_m=np.zeros((2,3)),
                              compliance_m_per_N=np.diag([1.,1.,3.,3.])*1e-5)
    a = infer_patch(**args)
    assert a.valid
    np.testing.assert_allclose(a.friction_on_object_world_N[:,1],[.3,.1],atol=1e-10)


def test_unloaded_patch_does_not_create_friction():
    a = infer_patch(**(patch_args() | dict(normal_force_N=[0,0],required_contact_wrench=np.zeros(6),
                                         relative_velocity_world_mps=np.ones((2,3)))))
    assert a.valid and a.status == 'no_contact'
    np.testing.assert_array_equal(a.force_on_object_world_N,np.zeros((2,3)))


def test_area_weights_retain_wrench_and_outside_load_without_double_area():
    from scipy.sparse import csr_matrix
    W=np.zeros((80,2));W[0]=[.3,0];W[1]=[.7,.8]
    a=contact_array(points_world_m=[[.001,0,0],[.002,0,0]],force_on_sensor_world_N=[[0,1,-2],[0,2,-3]],
        normals_world=[[0,0,1]]*2,allocation_weights=csr_matrix(W),
        taxel_points_world_m=np.zeros((80,3)),origin_world_m=np.zeros(3),basis_world=np.eye(3),semantics='native')
    np.testing.assert_allclose(a.force_uvn_N[:2],[[0,.3,-.6],[0,2.3,-3.8]])
    np.testing.assert_allclose(a.outside_force_uvn_N,[0,.4,-.6])
    np.testing.assert_allclose(a.source_wrench_uvn,[0,3,-5,0,.008,.005])


def test_episode_window_preserves_moments_and_rejects_semantic_drift(tmp_path):
    import json
    from benchmark_v4.readout.vector80.v41_export import publish_episode,Episode
    from benchmark_v4.readout.vector80.native import UV
    n=42
    force=np.zeros((n,80,3));moment=np.zeros_like(force)
    moment[:,0,2]=np.arange(n)*1e-6
    arrays=dict(time_s=np.arange(n)*.005,force_uvn_N=force,valid=np.ones(force.shape,bool),
                moment_at_taxel_uvn_Nm=moment,taxel_uv_m=UV)
    output=tmp_path/'episode'
    publish_episode(arrays,{'uuid':'unit'},tmp_path,output,'rigid','test identity',source_digest='test')
    episode=Episode(output)
    assert len(episode)==2
    np.testing.assert_array_equal(episode[1]['moment_at_taxel_uvn_Nm'][:,0,2],moment[2:41:2,0,2])
    assert episode[1]['semantics']=='native'
    with pytest.raises(IndexError):episode[2]
    metadata=json.loads((output/'metadata.json').read_text());metadata['force_units']='Pa'
    (output/'metadata.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError,match='contract'):Episode(output)


def test_active_friction_disks_require_converged_distribution():
    a=infer_patch(**(patch_args()|dict(points_world_m=np.zeros((2,3)),normal_force_N=[.2,1.8],
        required_contact_wrench=[0,.8,2,0,0,0],compliance_m_per_N=np.diag([1.,1.,100.,100.])*1e-5)))
    assert a.valid and a.optimization_converged and a.iterations>0
    np.testing.assert_allclose(a.friction_on_object_world_N[:,1],[.1,.7],atol=1e-8)
    with pytest.raises(ValueError):infer_patch(**patch_args(),force_tolerance_N=float('inf'))


def test_reader_checks_native_frames_omitted_from_causal_windows(tmp_path):
    from benchmark_v4.readout.vector80.v41_export import Episode, publish_episode
    from benchmark_v4.readout.vector80.native import UV

    force = np.zeros((40, 80, 3))
    force[39, 2, 0] = np.nan
    arrays = dict(time_s=np.arange(40)*.005, force_uvn_N=force,
                  valid=np.ones(force.shape, bool), taxel_uv_m=UV)
    publish_episode(arrays, {'uuid': 'test'}, tmp_path, tmp_path/'invalid',
                    'sdf', 'test', semantics='estimated', source_digest='test')
    with pytest.raises(ValueError, match='validity'):
        Episode(tmp_path/'invalid')
    arrays['valid'][39, 2, 0] = False
    meta = publish_episode(arrays, {'uuid': 'test'}, tmp_path, tmp_path/'masked',
                           'sdf', 'test', semantics='estimated', source_digest='test')
    assert meta['local_surface_friction'] is None
    assert len(Episode(tmp_path/'masked')) == 1
