"""Capture one velocity-driven, non-contact Newton sphere pass in Universa80 UVN."""
import argparse
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from benchmark_v4.data.io import file_hash, publish_bytes, publish_json
from benchmark_v4.data.provenance import uuid7
from benchmark_v4.data.sensor_asset import mesh_triangles
from benchmark_v4.data.sensor_contract import sensor_definition
from benchmark_v4.observations.proximity import sphere_ranges
from benchmark_v4.paths import owned_output

HZ, RADIUS, RANGE = 200, .0046, .020
FIRST, LAST = 33, 38


def ramp(t, a, b):
    x = np.clip((t-a)/(b-a), 0., 1.)
    return x**3 * (10. + x*(-15. + 6.*x))


def command(t, sites):
    x = sites[FIRST, 0] + (sites[LAST, 0]-sites[FIRST, 0])*ramp(t, 3., 4.6)
    gap = .026 - .024*ramp(t, .4, 2.) + .024*ramp(t, 4.95, 5.85)
    return np.stack((x, np.full_like(t,sites[FIRST, 1]), sites[FIRST, 2]+RADIUS+gap),axis=-1)


def capture(output):
    import newton
    import warp as wp
    from newton.solvers import SolverSemiImplicit

    definition = sensor_definition()
    sites = np.array(definition['layout']['surface_xyz_m'])
    b = newton.ModelBuilder(gravity=0.)
    mount_r = Rotation.from_euler('zy', [21., -13.], degrees=True)
    mount_p = np.array([.032, -.018, .043])
    mount = wp.transform(mount_p, mount_r.as_quat())
    for name in ('housing','silicone'):
        tri = mesh_triangles(definition,name)
        vertices, ids = np.unique(tri.reshape(-1,3), axis=0, return_inverse=True)
        mesh = newton.Mesh(vertices, ids.ravel(), compute_inertia=False)
        idx = b.add_shape_mesh(-1,xform=mount,mesh=mesh,label=name)
        if name=='silicone':
            pad_shape = idx
    dt = 1/HZ
    t = np.arange(6*HZ+1,dtype=float)*dt
    desired = command(t, sites)
    target = b.add_body(xform=wp.transform(mount_r.apply(desired[0])+mount_p,wp.quat_identity()),label='sphere')
    sphere = b.add_shape_sphere(target,radius=RADIUS,label='proximity_target')
    model = b.finalize(device='cpu')
    solver = SolverSemiImplicit(model)
    state, other = model.state(), model.state()
    newton.eval_fk(model,model.joint_q,model.joint_qd,state)
    pad_pose = model.shape_transform.numpy()[pad_shape].astype(float)
    rotation = Rotation.from_quat(pad_pose[3:])
    radius = float(model.shape_scale.numpy()[sphere,0])
    world_velocity = mount_r.apply(np.diff(desired,axis=0))/dt
    centers, distances, masks = [], [], []
    velocity = np.zeros((1,6),np.float32)
    for i in range(len(t)):
        center_world = state.body_q.numpy()[target,:3].astype(float)
        local = rotation.inv().apply(center_world-pad_pose[:3])
        dist, hit = sphere_ranges(sites,local,radius,RANGE)
        centers.append(center_world)
        distances.append(dist)
        masks.append(hit)
        if i<len(world_velocity):
            velocity[0,:3] = world_velocity[i]
            state.body_qd.assign(velocity)
            state.clear_forces()
            solver.step(state,other,None,None,dt)
            state, other = other,state
    output = owned_output(output)
    output.mkdir(parents=True,exist_ok=False)
    buffer = BytesIO()
    np.savez_compressed(buffer,time_s=t, sites_pad_m=sites, pad_pose_world_xyzw=pad_pose,
                        center_world_m=centers, command_center_pad_m=desired, radius_m=radius,
                        max_range_m=RANGE,distance_m=distances,hit_mask=masks)
    publish_bytes(output/'episode.npz',buffer.getvalue())
    publish_json(output/'capture.json',dict(uuid=uuid7(), schema='tacforge.proximity.sphere.1',sensor='universa80',
        backend='Newton SolverSemiImplicit on CPU', newton=version('newton'), warp=version('warp-lang'),
        isaacsim_environment=version('isaacsim'), control='prescribed linear velocity; Newton integrates the sphere position',
        solver_steps=len(t)-1,dt_s=dt,raw_hz=HZ,range_m=RANGE,radius_m=radius,
        sample_phase='initial state then post-step poses', coupling_mode='observation_only',
        distance_semantics='forward UVN +n distance from unloaded CAD site to first sphere surface, metres; miss = NaN with false mask',
        contact='non-contact trajectory, zero gravity, no contact solve',sites='canonical Universa80 order; first and last aligned channels 33 and 38 (zero-based)',
        stages_s=dict(approach=[.4,2.],hold=[2.,3.],sweep=[3.,4.6],retract=[4.95,5.85]),
        meshes_sha256={k:v['sha256'] for k,v in definition['meshes'].items()},array_sha256=file_hash(output/'episode.npz'),
        capture_source_sha256=file_hash(__file__), observer_source_sha256=file_hash(Path(__file__).parents[1]/'observations/proximity.py')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    capture(parser.parse_args().output)
