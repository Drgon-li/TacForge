"""Universa80 reference geometry and channel ordering."""
import json
import numpy as np
from benchmark_v4.paths import ROOT

DEFAULT_SENSOR = 'universa80'


def sensor_definition(sensor=DEFAULT_SENSOR):
    if sensor == 'universa80':
        return json.loads((ROOT / 'assets/universa/sensor.json').read_text())
    raise ValueError(f"Unknown sensor: {sensor}")


def taxel_uv_m(sensor=DEFAULT_SENSOR):
    d = sensor_definition(sensor)
    uv = np.asarray(d['layout']['uv_m'], dtype=np.float64)
    if uv.shape != (d['layout']['count'], 2) or not np.isfinite(uv).all():
        raise ValueError('invalid layout coordinates')
    return uv.copy()

def validate_nominal_footprint(value: np.ndarray, *, sensor=DEFAULT_SENSOR, atol_m: float=1e-09) -> None:
    value = np.asarray(value, dtype=np.float64).reshape(2)
    bounds = np.asarray(sensor_definition(sensor)['layout']['active_bounds_uv_m'])
    expected = bounds[1] - bounds[0]
    if not np.allclose(value, expected, rtol=0.0, atol=atol_m):
        raise ValueError(f'sensor footprint {value.tolist()} != {expected.tolist()}')
