"""Mechanical profiles used by the Universa80 solver adapters."""
from copy import deepcopy
from .config import digest


def apply_profile(plan, name):
    methods = {'spring_radius_v15_candidate': 'spring_balls', 'hydro_v37': 'hydroelastic'}
    if name not in methods or plan['sensor']['method'] != methods[name]:
        raise ValueError(f'Unsupported sensor and profile combination: {name}')
    plan = deepcopy(plan)
    sensor, protocol = plan['sensor'], plan['protocol']
    protocol['capture_solver_step'] = True
    protocol['research_profile'] = name
    status = dict(name=name, full_matrix_qualified=False, hardware_calibrated=False,
                  neural_training_started=False)
    if name == 'spring_radius_v15_candidate':
        mechanics = sensor['mechanics']
        mechanics['radius_m'] = .001
        mechanics['rotational_inertia_kg_m2'] = .4 * mechanics['mass_kg'] * .001**2
        status['scope'] = 'isolated SDK release candidate, main not promoted'
    else:
        sensor['hydroelastic'].update(mc_edge_clamp_min=0., tangent_law='implicit_velocity')
        sensor['solver'].update(dt_s=.00005, iterations=100, tolerance=1e-8, ls_tolerance=.01)
        sensor['readout']['surface_sample_hz'] = 200.
        sensor['version'] = 'hydro-v17-implicit-tangent-candidate'
        protocol.update(recording_policy='hydro-prestate-v2', capture_collision=True)
    del sensor['sensor_config_hash']
    sensor['sensor_config_hash'] = digest(sensor)
    plan['scenario_hash'] = digest(protocol)
    plan['profile_status'] = status
    return plan
