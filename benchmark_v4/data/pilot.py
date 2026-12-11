"""Stage-one-only, deterministic scenario groups; no formal collection entry."""
from dataclasses import dataclass, asdict
import numpy as np

@dataclass(frozen=True)
class Scenario:
    id: str
    task: str
    shape: str = 'sphere'
    radius_m: float = 0.003
    size_m: tuple = (0.01, 0.008, 0.002)
    uv_m: tuple = (0.0, 0.0)
    yaw_rad: float = 0.0
    spacing_m: float = 0.003
    depth_m: float = 0.0001
    duration_s: float = 2.4
    move_axis: tuple = (1.0, 0.0)
    move_start_s: float = 1.02
    move_distance_m: float = 0.001
    load_N: float = 0.15
    slip_kind: str = 'static'
    split: str = 'train'

    def metadata(self):
        return dict(asdict(self), stage='pilot', native_hz=200, physics_dt_s=0.0001, geometry_instance_id=self.id, scenario_group=self.id)

def pilot():
    out = []
    for i in range(8):
        out.append(Scenario(f'A1_{i:02}', 'A1', shape=('sphere', 'flat', 'bar', 'sphere')[i % 4], radius_m=(0.002, 0.003)[i % 2], uv_m=((i % 3 - 1) * 0.003, (i // 3 - 1) * 0.002), depth_m=(5e-05, 0.00015)[i % 2], split='val' if i >= 6 else 'train'))
    for i in range(8):
        out.append(Scenario(f'A2_{i:02}', 'A2', shape='single' if i in (0, 6) else 'dual', spacing_m=(0.0025, 0.003, 0.0035, 0.004, 0.005, 0.006, 0.003, 0.0045)[i], yaw_rad=i % 2 * np.pi / 4, uv_m=(0.002, 0.002) if i == 6 else ((i % 3 - 1) * 0.002, 0.0), split='val' if i >= 6 else 'train'))
    for i, angle in enumerate((0, 30, 90, 135)):
        out.append(Scenario(f'A3_{i:02}', 'A3', shape='bar', yaw_rad=np.deg2rad(angle), split='val' if i == 3 else 'train'))
    for i, axis in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        out.append(Scenario(f'C1_{i:02}', 'C1', radius_m=0.002, move_axis=axis, move_start_s=(0.98, 1.06, 1.1, 1.02)[i], split='val' if i == 3 else 'train'))
    for i in range(8):
        out.append(Scenario(f'B1_{i:02}', 'B1', shape=('flat', 'sphere')[i % 2], load_N=(0.05, 0.15, 0.3, 0.15)[i % 4], uv_m=(0.002, 0.002) if i == 7 else ((i % 3 - 1) * 0.002, 0), split='val' if i >= 6 else 'train'))
    kinds = ('static', 'translation', 'rotation', 'mixed', 'air', 'translation', 'static', 'mixed')
    for i, kind in enumerate(kinds):
        out.append(Scenario(f'D1_{i:02}', 'D1', shape='flat', slip_kind=kind, load_N=0.2 if i >= 6 else 0.15, uv_m=(0.002, -0.001) if i >= 5 else (0.0, 0.0), move_start_s=(1.0, 1.08, 1.0, 1.08, 1.0, 1.12, 1.0, 1.13)[i], split='val' if i >= 6 else 'train'))
    return out

def half_height(s):
    if hasattr(s,'contact_half_height_m'):return s.contact_half_height_m
    return s.radius_m if s.shape == 'sphere' else 0.002 if s.shape == 'bar' else 0.001

def effective_condition(s):
    """Exclude administrative IDs; ignore parameters unused by this geometry/task."""
    d = s.metadata() if isinstance(s, Scenario) else dict(s)
    for k in ('id', 'split', 'scenario_group', 'geometry_instance_id', 'stage'):
        d.pop(k, None)
    if d['shape'] != 'dual':
        d.pop('spacing_m', None)
    if d['shape'] != 'sphere':
        d.pop('radius_m', None)
    if d['shape'] != 'flat':
        d.pop('size_m', None)
    if d['task'] not in ('C1', 'D1'):
        for k in ('move_axis', 'move_start_s', 'move_distance_m', 'slip_kind'):
            d.pop(k, None)
    if d['task'] != 'C1':
        for k in ('move_axis', 'move_distance_m'):
            d.pop(k, None)
    if d['task'] not in ('B1', 'D1'):
        d.pop('load_N', None)
    return d

def smooth(t, start, duration):
    q = np.clip((t - start) / duration, 0, 1)
    return (10 * q ** 3 - 15 * q ** 4 + 6 * q ** 5, 30 * q * q * (1 - q) ** 2 / duration)

def command(s, t):
    a, da = smooth(t, 0.5, 0.3)
    b, db = smooth(t, 1.95, 0.2)
    gap = 0.0004 - (0.0004 + s.depth_m) * a + (0.0004 + s.depth_m) * b
    vz = -(0.0004 + s.depth_m) * da + (0.0004 + s.depth_m) * db
    xy = np.asarray(s.uv_m, float).copy()
    v = np.zeros(2)
    if s.task == 'C1':
        f, df = smooth(t, s.move_start_s, 0.25)
        r, dr = smooth(t, s.move_start_s + 0.45, 0.25)
        xy += np.asarray(s.move_axis) * s.move_distance_m * (f - r)
        v = np.asarray(s.move_axis) * s.move_distance_m * (df - dr)
    if s.task == 'D1' and s.slip_kind == 'air':
        gap = 0.0004
        vz = 0.0
    return (np.r_[xy, gap], np.r_[v, vz])
