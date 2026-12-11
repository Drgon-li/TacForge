from dataclasses import dataclass, asdict
import numpy as np
COMPONENTS = {'RM_SDF_NORMAL_V1': {'layer': 'response_model', 'coupling_mode': 'observation_only', 'units': ['Pa', 'N'], 'parameters_used': ['young_pa', 'thickness_m', 'response_tau_s'], 'law': 'p=max(0,(E/h)*depth+(E/h)*tau*relative_sensor_normal_speed); active valid contact only', 'stiffness_unit': 'Pa/m', 'damping_unit': 'Pa*s/m', 'force_integration': 'p*quadrature_area_m2', 'capability': 'estimated local normal pressure; no material propagation or force feedback'}, 'RM_ELASTIC_LAYER_V1': {'layer': 'response_model', 'coupling_mode': 'observation_only', 'units': ['m'], 'parameters_used': ['young_pa', 'poisson', 'thickness_m', 'fixed_bottom_geometry', 'FE_grid'], 'input': 'N per finite surface triangle', 'operator_unit': 'm/N', 'capability': 'quasistatic finite-layer linear elasticity; no inertia, hysteresis or free rebound'}, 'CB_MPM_ELASTIC_V1': {'layer': 'contact_backend', 'coupling_mode': 'prescribed_boundary', 'units': ['m', 'm/s'], 'capability': 'experimental material-state dynamics; qualification required', 'native_force_status': 'impulse channel audit required; projection corrections not included'}}

@dataclass(frozen=True)
class Material:
    young_pa: float = 1000000.0
    poisson: float = 0.45
    density_kg_m3: float = 1100.0
    thickness_m: float = 0.0015
    response_tau_s: float = 0.001

    def __post_init__(self):
        if not all((np.isfinite(v) for v in asdict(self).values())):
            raise ValueError('nonfinite material')
        if self.young_pa <= 0 or not -1 < self.poisson < 0.5 or min(self.density_kg_m3, self.thickness_m) <= 0 or (self.response_tau_s < 0):
            raise ValueError('invalid material')

def quadrature(nu=64, nv=48):
    if min(nu, nv) < 1:
        raise ValueError('empty grid')
    du, dv = (0.0273 / nu, 0.0192 / nv)
    u = (np.arange(nu) + 0.5) * du - 0.0273 / 2
    v = (np.arange(nv) + 0.5) * dv - 0.0192 / 2
    centres = np.stack(np.meshgrid(u, v, indexing='ij'), -1).reshape(-1, 2)
    offsets = np.array([[a, b] for a in [-1, 1] for b in [-1, 1]]) * np.array([du, dv]) / (2 * np.sqrt(3))
    uv = (centres[:, None, :] + offsets).reshape(-1, 2)
    return (np.c_[uv, np.zeros(len(uv))], np.full(len(uv), du * dv / 4))

def local_response(depth, inward_velocity, valid, area, material=Material()):
    depth, velocity, valid, area = map(np.asarray, (depth, inward_velocity, valid, area))
    if not depth.shape == velocity.shape == valid.shape == area.shape:
        raise ValueError('shape mismatch')
    if not np.all(np.isfinite(area) & (area > 0)):
        raise ValueError('invalid quadrature areas')
    valid = valid.astype(bool) & np.isfinite(depth) & np.isfinite(velocity)
    pressure = np.full(depth.shape, np.nan)
    pressure[valid] = 0
    active = valid & (depth > 0)
    kp = material.young_pa / material.thickness_m
    pressure[active] = np.maximum(0, kp * depth[active] + kp * material.response_tau_s * velocity[active])
    return (pressure, pressure * area, valid)

def command(t, moving=False):
    """Prescribed rigid boundary: centre offsets and analytic velocities, SI."""
    segments = [(0.5, 0.0004, 0.0004), (0.1, 0.0004, 0), (0.1, 0, -0.0001), (0.2, -0.0001, -0.0001)]
    extra = 1.4 if moving else 0
    if moving:
        segments.append((extra, -0.0001, -0.0001))
    segments += [(0.1, -0.0001, 0), (0.1, 0, 0.0004), (0.3, 0.0004, 0.0004)]

    def blend(s):
        return (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5, 30 * s * s * (1 - s) ** 2)
    start = 0.0
    gap = 0.0004
    speed = 0.0
    for duration, a, b in segments:
        if t <= start + duration + 1e-12:
            s = np.clip((t - start) / duration, 0, 1)
            q, dq = blend(s)
            gap = a + (b - a) * q
            speed = (b - a) * dq / duration
            break
        start += duration
    u = -0.001 if moving else 0.0
    vu = 0.0
    if moving:
        for a, b, begin in [(-0.001, 0.001, 0.9), (0.001, -0.001, 1.6)]:
            if t >= begin:
                s = np.clip((t - begin) / 0.5, 0, 1)
                q, dq = blend(s)
                u = a + (b - a) * q
                vu = (b - a) * dq / 0.5
    return (np.array([u, 0, gap]), np.array([vu, 0, speed]))
CASES = ('flat', 'sphere', 'dual_close', 'dual_wide', 'bar0', 'bar45', 'move')

def scenario(case):
    """Method-independent external geometry and commanded timeline identity."""
    from pathlib import Path
    from benchmark_v4.data.provenance import sha256_file
    if case not in CASES:
        raise ValueError(case)
    return dict(case=case, layout='canonical92', footprint_m=[0.0273, 0.0192], thickness_m=0.0015, readout_hz=200, protocol='normal-response-seven-v1', depth_m=0.0001, clearance_m=0.0004, phase_durations_s=[0.5, 0.1, 0.1, 0.2, 0.1, 0.1, 0.3], motion_extra_s=1.4 if case == 'move' else 0, trajectory='quintic_rest_to_rest', geometry_catalog_sha256=sha256_file(Path(__file__).resolve().parents[1] / 'data/geometry_catalog.py'))
