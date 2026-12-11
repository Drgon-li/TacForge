"""One resolved sensor configuration per layout/method, shared across fixtures."""
from pathlib import Path
import hashlib
import json
import re
import numpy as np

import os
PROJECT = Path(os.environ.get('TACFORGE_ISAAC_PROJECT', next(p for p in Path(__file__).resolve().parents if p.name == '_native'))).resolve()
METHODS = ("rigid", "spring_balls", "flex", "hydroelastic")
SCENARIOS = ("standalone_press80",)
SHAPES = ("box", "sphere", "cylinder", "wedge", "l_shape", "two_tips")
GRASP_PHASES=[("settle",.08),("approach",.12),("close",.45),("grip_hold",.15),("lift",.25),("lift_hold",.25),("lower",.25),("place_hold",.15),("release",.25),("retreat",.15),("end",.15)]

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def layout(name):
    if name == "array80":
        uv = np.array([[(col - 3.5) * .0025, (row - 4.5) * .0025] for row in range(10) for col in range(8)])
        size = [.020, .025, .0015]
        provenance = {"source": "declared-8x10-2p5mm-research-layout-v1", "channel_order": "row*8+col; u=8 columns, v=10 rows", "electrical_channel_map_verified": False, "footprint_and_thickness": "simulation assumptions, not recovered CAD"}
    else:
        raise ValueError(name)
    if len(np.unique(uv, axis=0)) != len(uv) or not np.isfinite(uv).all():
        raise ValueError("Invalid layout")
    return {"name": name, "count": len(uv), "uv_m": uv.tolist(), "size_uvn_m": size, "provenance": provenance, "layout_hash": digest(uv.tolist())}

def sensor_config(name, method, rigid_grid=(1, 1)):
    if method not in METHODS:
        raise ValueError(method)
    li = layout(name)
    grid = tuple(int(n) for n in rigid_grid)
    if len(grid) != 2 or min(grid) < 1 or max(grid) > 32:
        raise ValueError("Rigid grid needs two counts in [1,32]")
    common = {"version": "sensor-v3-independent-state-snapshots", "layout": li, "method": method,
              "frame": "right handed (u,v,n); n outward; vector channels explicitly declare basis",
              "readout_reference": "last_valid_precontact_native_snapshot", "spatial_filter": False, "temporal_filter": False}
    if method == "flex":
        common.update(material={"young_pa": 1e6, "poisson": .45, "density_kg_m3": 1100., "objective_strain_viscosity": 10.},
            mesh={"cells_uvn": [16, 24, 6]}, mounting={"law": "finite_area_bond", "k_area_n_m3": 1e10, "profile": "standalone-flat-fixed-host"},
            contact={"k_area_n_m3": 1e11, "c_area_ns_m3": 1e6, "mu": .5, "friction_epsilon_m_s": .0001,
                     "law_surface_offset_m": .000035, "particle_radius_m": .000025, "shape_margin_m": .00001, "quadrature_per_triangle": 48},
            solver={"name": "Newton1.2.1_GripperVBD_extension", "dt_s": .0001, "iterations": 400, "rigid_tail_iterations": 16, "tile": True},
            native_force_source="same two-way area contact law inside converged VBD iteration; not unused Contacts.rigid_contact_force",
            readout={"law": "material-coordinate Voronoi region integral", "channel_count": li["count"]})
    else:
        common.update(material={"volume_deformation": "unsupported"}, mounting={"profile": "same-fixed-local-host"},
            contact={"mu": .5, "ke_n_m": 1e5, "kd_ns_m": 632.4555320336759, "margin_m": 0., "margin_policy":"explicit zero; hydroelastic has separately declared collision gap"},
            solver={"name": "Newton.SolverMuJoCo", "dt_s": .0001, "iterations": 100, "integrator": "implicitfast", "cone": "elliptic", "impratio":100.})
        if method == "rigid":
            common["solver"]["collision_pipeline"]="Newton native contacts on GPU; MuJoCo native CPU reference only"
            common["contact"]["collision_gap_m"]=0.
            common["array"] = {"grid_uv": list(grid), "gap_m": 0., "native_elements": grid[0] * grid[1]}
            common["readout"] = {"law": "exact per-collider identity sum", "channel_count": grid[0] * grid[1], "taxel_representation": "derived only"}
        elif method == "spring_balls":
            common["mechanics"] = {"radius_m": .00075, "mass_kg": .0002, "armature_kg": .0005,
                "k_n_m": 350., "c_ns_m": .67, "travel_range_m": [-.0008, .00005], "spring_target_m": 0.,
                "rotational_inertia_kg_m2": .4*.0002*.00075**2,
                "inertia_policy": "restore authored positive sphere tensor before solver construction; no state projection",
                "profile": "declared-sdk-initial-v2; not yet certified checkpoint collector equivalence"}
            common["readout"] = {"law": "exact per-ball collider identity sum", "channel_count": li["count"]}
        else:
            common["hydroelastic"] = {"kh_n_m3": 1e10, "collision_gap_m":0.,"effective_pressure_viscosity_n_s_m3":1e6,"normal_law":"owned physical-compliance adapter; no effective-mass normalization of measured forces", "sdf_resolution": None, "sdf_target_voxel_size_m":.0001,"sdf_narrow_band_m":[-.002,.002],"reduce_contacts": True,"anchor_contact":True,"moment_matching":True,"pre_prune_contacts":False,"surface_acquisition_hz":200,
                "buffer_fraction":1.,"buffer_mult_iso":4,"buffer_mult_contact":4,
                "contact_surface_output": True, "rigid_contact_max": 8192, "source": "installed Newton 1.2.1 HydroelasticSDF"}
            common["readout"] = {"law": "native patch and solved contact records", "taxel_representation": "derived only"}
    common["sensor_config_hash"] = digest(common)
    return common

def scenario_plan(scenario, method, shape="box", rigid_grid=(1, 1), depth_m=.0001, offset_uv_m=(0., 0.)):
    if scenario not in SCENARIOS or shape not in SHAPES:
        raise ValueError("Unknown scenario/shape")
    if not 0 < depth_m <= .0002 or len(offset_uv_m) != 2 or not np.isfinite(offset_uv_m).all():
        raise ValueError("Initial development depth must be in (0,0.2] mm and offsets finite")
    name = "array80"
    config = sensor_config(name, method, rigid_grid)
    protocol = {"scenario": scenario, "shape": shape, "depth_m": depth_m, "offset_uv_m": list(offset_uv_m),
                "initial_gap_m": .0004, "settle_s": .03, "approach_s": .08, "hold_s": .08, "unload_s": .08, "release_s": .04,
                "indenter_mass_kg": .05, "guide": "finite-stiffness prismatic drive, no object pose writes", "control_ke_n_m": 1e5, "control_kd_ns_m": 140.,
                "control_force_limit_n": 10., "robot_drive":{"ke":5e4,"effective_damping":500.,"NewtonVBD1p2_target_kd":.01,"SolverMuJoCo_target_kd":500.},
                "object_size": "box 4mm; sphere R2mm; cylinder R2mm/H4mm; compound fixtures explicit"}
    from .geometry import parts
    protocol["geometry_parts"]=parts(shape)
    protocol["geometry_library_version"]="six-shape-v4-cylinder-side-and-explicit-wedge"
    if method=="flex":
        protocol['press_stationarity']={'version':'raw_settle_v34','window_s':.08,'window_steps':800,'ready_duration_s':.03,'maximum_wait_s':1.2,'minimum_load_N':1e-4,'force_CV_max':.0025,'force_half_change_max':.0025,'guide_span_m_max':2e-7}
        protocol['phase_timing_policy']='integer physics steps; record complete load_settle until raw local-normal and axis-force stability qualified; then 80ms measured hold; timeout fails before unload'
    return {"sensor": config, "protocol": protocol, "scenario_hash": digest(protocol), "status": "PLAN_ONLY"}
