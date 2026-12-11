"""Check support, rigid-body balance, and release on a recorded free sphere."""
from pathlib import Path

import numpy as np

from benchmark_v4.data.io import file_hash
from benchmark_v4.readout.vector80.native import load, read


def check(capture):
    capture = Path(capture)
    cfg = read(capture / 'capture.json')
    source = capture / 'capture.npz'
    if cfg.get('capture_sha256') != file_hash(source):
        raise ValueError('Native capture hash mismatch')
    data = load(source)
    t = data['time_s']
    np.testing.assert_allclose(t, np.arange(560) / 200, rtol=0, atol=1e-10)
    hold = (t >= cfg['hold_s'][0]) & (t < cfg['hold_s'][1])
    tail = t >= 2.65
    opening = (t >= cfg.get('opening_s',2.03)) & ~tail
    mass, gravity = cfg['mass_kg'], cfg['gravity_mps2']
    weight = mass * gravity
    reaction = data['native_on_ball_N'].sum(axis=2)
    if 'outside_on_ball_N' in data:
        reaction = reaction + data['outside_on_ball_N']
    floor = data['floor_on_ball_N']
    z = data['pose'][:, 0, 2]
    drift = float(np.ptp(z[hold]))
    rise = float(z[hold].min() - cfg['radius_m'])
    supported = float(np.linalg.norm(floor[hold], axis=1).max())
    upward = float(reaction[hold, :, 2].sum(axis=1).mean())
    rel_tolerance = max(1e-5, .01 * weight)
    if 'obj_acc' in data:
        external = data['external_on_ball_world_wrench']
        residual = reaction.sum(1) + floor + external[:, :3] - mass * (data['obj_acc'][:, :3] + [0, 0, gravity])
    else:
        residual = data['force_balance_residual_N']
    error = float(abs(residual[hold]).max())
    net_upward = reaction[:, :, 2].sum(axis=1)
    peak_opening = np.flatnonzero(opening)[np.argmax(abs(net_upward[opening]))]
    gates = dict(
        lifted=rise > .005,
        floor_clear_during_hold=supported < 1e-5,
        both_pads_bearing=bool((reaction[hold, :, 2] > 0).all()),
        weight_supported=bool(abs(upward - weight) < .01 * weight),
        hold_force_balance=error < rel_tolerance,
        hold_stable=drift < .0001,
        released=bool(abs(reaction[tail]).max() <= 1e-5 and floor[tail, 2].mean() >= .9 * weight),
    )
    return dict(method=cfg['method'], uuid=cfg['uuid'], backend=cfg['contact_backend'],
                force_semantics='native', source_capture_sha256=cfg['capture_sha256'],
                passed=all(gates.values()), gates=gates, frames=len(t),
                hold_frames=int(hold.sum()), weight_N=weight, hold_upward_N=upward,
                hold_floor_peak_N=supported, hold_balance_max_N=error,
                release_protocol=cfg.get('release_protocol','air_release'),
                hold_rise_mm=rise*1000, hold_drift_um=drift*1e6,
                release_tail_floor_mean_N=float(floor[tail, 2].mean()),
                release_tail_pad_max_N=float(abs(reaction[tail]).max()),
                opening_pad_vertical_peak_N=float(net_upward[peak_opening]),
                opening_pad_peak_time_s=float(t[peak_opening]),
                floor_force_at_opening_pad_peak_N=float(floor[peak_opening,2]),
                check_scope='free sphere lift, stationary hold and release; balance gate applies to hold')
