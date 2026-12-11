"""Approved data menu; executable segment-one cases, not a collection queue."""
from dataclasses import asdict, dataclass
import numpy as np
from benchmark_v4.data.pilot import Scenario, smooth

@dataclass(frozen=True)
class Case(Scenario):
    duration_s: float = 3.0
    split: str = 'review_only'
    radius_m: float = 0.004
    mu_reference: float = 0.5
    excitation_ratio: float = 1.5
    fixture_profile: str = 'legacy_v1'
    dt_s: float = 0.0001
    solver_impratio: float = 100.0
    collision_source: str = 'newton'
    execution: str = 'graph'
    contact_profile: str = 'baseline'
    epa_contact_fix: bool = False
    approach_force_limit_N: float | None = None

    def metadata(self):
        data = asdict(self)
        if self.approach_force_limit_N is None:
            data.pop('approach_force_limit_N')
        return dict(data, stage='phase2_segment1', native_hz=200, geometry_instance_id=self.id, scenario_group=self.id)

def drive(s, t, q, v, release_q=None):
    """Explicit generalized-force PD fixture. No state/velocity writes.

    q = translation relative to initial centre + yaw; units m,m,m,rad.
    Air releases tangent/yaw only; normal stays at the initial positive gap.
    Damping is an applied fixture load, saved separately from command and servo.
    """
    if s.fixture_profile == 'motion_v2':
        result = motion_drive(s, t, q, v, release_q)
        if s.approach_force_limit_N is not None and t < 0.65:
            if s.approach_force_limit_N <= 0:
                raise ValueError('positive approach force limit required')
            result['requested_servo'] = result['servo'].copy()
            result['servo'][2] = max(result['servo'][2], -s.approach_force_limit_N)
            result['total'] = result['servo'] + result['load'] + result['damper']
        return result
    a, da = smooth(t, 0.5, 0.15)
    target = np.array([*s.uv_m, -0.0004 * a, 0.0])
    velocity = np.array([0.0, 0.0, -0.0004 * da, 0.0])
    kp = np.array([1000000.0, 1000000.0, 1000000.0, 1.0])
    kd = np.array([2 * np.sqrt(1000000.0 * 0.05)] * 3 + [0.002])
    enabled = np.ones(4)
    load = np.zeros(4)
    damper = np.zeros(4)
    if s.slip_kind == 'air' and s.task == 'D1':
        target[2] = 0.0
        velocity[2] = 0.0
    if t >= 0.65:
        if s.task == 'D1':
            enabled[[0, 1, 3]] = 0.0
        if s.slip_kind != 'air' or s.task == 'B1':
            enabled[2] = 0.0
            ramp, _ = smooth(t, 0.65, 0.2)
            load[2] = -s.load_N * ramp
            damper[2] = -100.0 * v[2]
        if s.task == 'D1':
            sign = 1.0 if 0.95 <= t < 1.25 else -1.0 if 1.45 <= t < 1.75 else 0.0
            force = s.excitation_ratio * s.mu_reference * s.load_N * sign
            if s.slip_kind in ('translation', 'mixed', 'air'):
                load[0] = force
            if s.slip_kind in ('rotation', 'mixed', 'air'):
                load[3] = force * 0.004
            damper[[0, 1]] = -40.0 * v[[0, 1]]
            damper[3] = -0.001 * v[3]
    if t >= 2.35 and (not (s.task == 'D1' and s.slip_kind == 'air')):
        if release_q is None:
            raise ValueError('measured release state required')
        u, du = smooth(t, 2.35, 0.25)
        target[2] = release_q[2] * (1 - u)
        velocity[2] = -release_q[2] * du
        enabled[2] = 1.0
        load[2] = 0.0
        damper[2] = 0.0
    servo = enabled * (kp * (target - q) + kd * (velocity - v))
    servo = np.clip(servo, [-1000] * 3 + [-1], [1000] * 3 + [1])
    return dict(total=servo + load + damper, servo=servo, load=load, damper=damper, target=target, target_velocity=velocity, servo_enabled=enabled)

def timing(s):
    return dict(unload_start_s=4.2, unload_end_s=4.5, hold_start_s=3.6, hold_end_s=4.1, release_check_s=4.8, drive_start_s=1.0, drive_end_s=3.1) if s.fixture_profile == 'motion_v2' else dict(unload_start_s=2.35, unload_end_s=2.6, hold_start_s=1.9, hold_end_s=2.3, release_check_s=2.8, drive_start_s=0.95, drive_end_s=1.75)

def motion_drive(s, t, q, v, release_q=None):
    a, da = smooth(t, 0.5, 0.15)
    target = np.array([*s.uv_m, -0.0004 * a, 0.0])
    velocity = np.array([0.0, 0.0, -0.0004 * da, 0.0])
    kp = np.array([1000000.0, 1000000.0, 1000000.0, 1.0])
    kd = np.array([2 * np.sqrt(1000000.0 * 0.05)] * 3 + [0.002])
    enabled = np.ones(4)
    load = np.zeros(4)
    damper = np.zeros(4)
    air = s.task == 'D1' and s.slip_kind == 'air'
    if air:
        target[2] = 0.0
        velocity[2] = 0.0
    if t >= 0.65:
        if s.task == 'D1':
            enabled[[0, 1, 3]] = 0.0
        if not air:
            enabled[2] = 0.0
            ramp, _ = smooth(t, 0.65, 0.2)
            load[2] = -s.load_N * ramp
            damper[2] = -100.0 * v[2]
        if s.task == 'D1':
            pos = smooth(t, 1.0, 0.15)[0] - smooth(t, 1.75, 0.15)[0]
            neg = smooth(t, 2.2, 0.15)[0] - smooth(t, 2.95, 0.15)[0]
            f = s.excitation_ratio * s.mu_reference * s.load_N * (pos - neg)
            if s.slip_kind in ('translation', 'mixed', 'air'):
                load[0] = f
            if s.slip_kind in ('rotation', 'mixed', 'air'):
                load[3] = f * 0.006
            damper[:2] = -8.0 * v[:2]
            damper[3] = -0.0005 * v[3]
    if t >= 4.2 and (not air):
        if release_q is None:
            raise ValueError('measured release state required')
        u, du = smooth(t, 4.2, 0.3)
        target[2] = release_q[2] * (1 - u)
        velocity[2] = -release_q[2] * du
        enabled[2] = 1.0
        load[2] = 0.0
        damper[2] = 0.0
    servo = np.clip(enabled * (kp * (target - q) + kd * (velocity - v)), [-1000] * 3 + [-1], [1000] * 3 + [1])
    return dict(total=servo + load + damper, servo=servo, load=load, damper=damper, target=target, target_velocity=velocity, servo_enabled=enabled)
