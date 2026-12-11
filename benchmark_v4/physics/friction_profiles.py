"""Versioned V4.1 mechanical candidates; never change the released defaults."""
from copy import deepcopy
from math import sqrt

import numpy as np

from benchmark_v4.data.io import fingerprint

SPRING_PROFILE = 'universa80_v41_k25k_zeta085_tc600us'


def spring_sensor(sensor, profile=SPRING_PROFILE):
    if profile != SPRING_PROFILE or sensor['method'] != 'spring_balls':
        raise ValueError('V4.1 spring profile requires the spring_balls backend')
    result = deepcopy(sensor)
    mechanics = result['mechanics']
    mass = mechanics['mass_kg'] + mechanics['armature_kg']
    if mass <= 0 or mechanics['travel_range_m'][0] >= 0:
        raise ValueError('Invalid spring effective mass or compression travel')
    stiffness, zeta, time_s = 25000., .85, .0006
    mechanics.update(k_n_m=stiffness, c_ns_m=2*zeta*sqrt(stiffness*mass))
    result['contact'].update(ke_n_m=1/time_s**2, kd_ns_m=2/time_s)
    result['v41_profile'] = dict(
        name=profile, status='candidate_pending_full_physical_acceptance',
        damping_ratio=zeta, effective_mass_kg=mass,
        expected_geom_solref=[time_s, 1.],
        nominal_spring_capacity_N=-stiffness*mechanics['travel_range_m'][0],
        source='collection V4.3 k25k/zeta085/tc600us definition, independently implemented',
        mass_semantics='one slider per taxel; multiple sphere shapes share its mass and stiffness')
    result.pop('sensor_config_hash', None)
    result['sensor_config_hash'] = fingerprint(result)
    return result


def verify_compiled_contact(model, sensor):
    """Check actual solver geoms, including the opposing probe, before stepping."""
    expected = sensor['v41_profile']['expected_geom_solref']
    groups = {'sensor_element_': [], 'target_': []}
    for i in range(model.ngeom):
        name = model.geom(i).name.rsplit('/', 1)[-1]
        for prefix, rows in groups.items():
            if name.startswith(prefix):
                rows.append(np.asarray(model.geom_solref[i]).copy())
    if any(not rows for rows in groups.values()):
        raise ValueError('Missing sensor or probe compiled contact geometry')
    for rows in groups.values():
        np.testing.assert_allclose(rows, np.broadcast_to(expected, np.shape(rows)),
                                   rtol=1e-5, atol=1e-10)
    return {prefix: dict(count=len(rows), values=np.unique(rows, axis=0).tolist())
            for prefix, rows in groups.items()}
