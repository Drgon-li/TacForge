"""Reconstruct selected flat-probe shear estimates from the Newton spring episode."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from benchmark_v4.data.io import file_hash
from benchmark_v4.observations.material import Material
from benchmark_v4.observations.universa import surface_quadrature
from benchmark_v4.paths import owned_output
from benchmark_v4.readout.vector80.native import load, read
from benchmark_v4.readout.vector80.response import estimate_blocks
from benchmark_v4.readout.vector80.v41_export import publish_episode


def quadrature():
    points, area, thickness, _ = surface_quadrature()
    return dict(query_world_m=points,quadrature_projected_area_m2=area,local_thickness_m=thickness)


def box_depth(points, position, rotation, half):
    """Exact outward-axis depth for the upright flat-box probe."""
    local = (points-position) @ rotation
    inside = (np.abs(local)<half).all(1)
    depth = np.where(inside, local[:,2]+half[2],0.)
    valid = np.isfinite(depth) & (depth<=.0015)
    return depth, valid


def query_blocks(st, scene, ref):
    target, = [part for part in scene['shapes'] if part['role']=='indenter']
    if (target['type']!='box' or np.any(np.asarray(target['position'])!=0)
            or not np.array_equal(target['quat_xyzw'],[0,0,0,1])):
        raise ValueError('Friction suite replays only the centered, upright flat box')
    pose = st['body_q'][:,scene['indenter_body']]
    if np.max(abs(pose[:,3:5]))>1e-10:
        raise ValueError('Flat box aperture requires yaw-only motion')
    rotation = Rotation.from_quat(pose[:,3:]).as_matrix()
    points = ref['query_world_m']
    half = np.asarray(target['half'])
    area = ref['quadrature_projected_area_m2']
    stiffness = Material(thickness_m=.002).young_pa / ref['local_thickness_m']
    tau = Material(thickness_m=.002).response_tau_s
    clock = st['time_s']
    for start in range(0,len(clock),40):
        stop = min(len(clock),start+40)
        depth = []
        valid = []
        force = []
        for i in range(start,stop):
            d, v = box_depth(points,pose[i,:3],rotation[i],half)
            f = area * np.where(d>0,np.maximum(0.,stiffness*(d-tau*st['qvel'][i,2])),0.)
            depth.append(d)
            valid.append(v)
            force.append(f)
        yield dict(time_s=clock[start:stop],depth_m=np.asarray(depth),valid=np.asarray(valid),
                   estimated_axis_force_N=np.asarray(force))


def replay(method, raw, output):
    cfg = read(raw / "config.json")
    if read(raw / "COMPLETE.json")["status"] != "CAPTURE_COMPLETE":
        raise ValueError("A complete spring-ball friction capture is required")
    for filename, digest in read(raw / "hashes.json")["files"].items():
        if file_hash(raw / filename) != digest:
            raise ValueError(f"Changed input {filename}")
    method_id = cfg.get("sensor", {}).get("method", cfg.get("method"))
    if method_id not in ("spring_balls", "isaac_spring_balls"):
        raise ValueError(f"Expected Newton spring balls, got {method_id}")
    state = load(raw / "native/state.npz", "time_s", "body_q", "qvel")
    scene = read(raw / "scene.json")
    ref = quadrature()
    params = read(Path(__file__).with_name("flat_shear.json"))[method]
    arrays, metrics = estimate_blocks(method, raw, state["time_s"], ref,
                                      query_blocks(state, scene, ref), **params)
    arrays["basis_world"] = arrays.pop("sensor_basis_world")
    arrays["interval_start_s"] = arrays.pop("step_start_s")
    arrays["interval_end_s"] = arrays.pop("step_end_s")
    arrays["outside_force_uvn_N"] = arrays.pop("outside_array_uvn_N")
    cfg = dict(cfg, observation_assumptions=dict(metrics, calibration_source="two simulated flat preload anchors"))
    return publish_episode(arrays, cfg, raw, output, method, "fixed CAD taxels",
                           semantics="estimated", coupling_mode="observation_only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("sdf", "elastic"))
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    replay(args.method, args.raw, owned_output(args.output))
