"""Causal 100 Hz / 20-frame reader shared by A/C and B/D derived tracks."""
import json
from pathlib import Path
import numpy as np
from benchmark_v4.data.layout import grid_layout
from benchmark_v4.data.codec import read_arrays
from benchmark_v4.data.sensor_contract import DEFAULT_SENSOR, sensor_definition, taxel_uv_m

def canonical_layout(uv, sensor=DEFAULT_SENSOR):
    definition = sensor_definition(sensor)['layout']
    uv = np.asarray(uv)
    if uv.shape != (definition['count'], 2) or not np.allclose(uv, taxel_uv_m(sensor), atol=1e-10, rtol=0):
        raise ValueError(sensor + ' physical coordinates and source order required; no padding or automatic rearrangement')
    layout = grid_layout(uv)
    if (layout['width'], layout['height'], layout['holes']) != (definition['columns'], definition['rows'], definition.get('holes', 0)):
        raise ValueError('noncanonical grid')
    layout['sensor_id'] = sensor
    layout['channels'] = definition['count']
    return layout

def history_at(t, tick):
    grid = tick - np.arange(19, -1, -1) / 100
    ids = np.searchsorted(t, grid + 1e-10, side='right') - 1
    if (ids < 0).any() or len(np.unique(ids)) != 20:
        raise ValueError('insufficient native causal history')
    age = grid - t[ids]
    if np.any(age < -1e-09) or np.any(age > 0.00500001):
        raise ValueError('missing/stale/future native observations')
    return ids

class EpisodeReader:

    def __init__(self, track, labels, label_manifest, unit, semantic, mean=None, std=None, sensor=DEFAULT_SENSOR):
        self.track = read_arrays(track)
        self.labels = read_arrays(labels)
        self.meta = json.loads(Path(label_manifest).read_text())
        self.unit = unit
        self.semantic = semantic
        if not unit or not semantic:
            raise ValueError('unit and semantic required')
        x = self.track['values']
        uv = self.track['taxel_uv_m']
        channels = sensor_definition(sensor)['layout']['count']
        if x.ndim != 2 or x.shape[1] != channels or uv.shape != (channels, 2):
            raise ValueError('track must match the explicitly selected sensor')
        if self.meta.get('sensor_id', sensor) != sensor:
            raise ValueError('label sensor identity differs from selected track')
        self.layout = canonical_layout(uv, sensor)
        self.time = self.track['time_s'] + self.meta.get('state_time_offset_s', 0.0)
        if not np.allclose(self.time, self.labels['time_s'], atol=1e-09, rtol=0):
            raise ValueError('readout/label sampling phase mismatch')
        if not np.allclose(np.diff(self.time), 0.005, atol=1e-08, rtol=0):
            raise ValueError('raw must be 200 Hz')
        self.mean = np.zeros(channels) if mean is None else np.asarray(mean)
        self.std = np.ones(channels) if std is None else np.asarray(std)
        if self.mean.shape != (channels,) or self.std.shape != (channels,) or not np.isfinite(self.mean).all() or not np.isfinite(self.std).all() or np.any(self.std <= 0):
            raise ValueError('invalid normalization')
        first = int(np.ceil((self.time[0] + 0.19 - 1e-10) * 100))
        last = int(np.floor((self.time[-1] + 1e-10) * 100))
        self.ticks = np.arange(first, last + 1) / 100
        for tick in self.ticks:
            history_at(self.time, tick)

    def __len__(self):
        return len(self.ticks)

    def valid_window_indices(self):
        """Explicitly enumerate complete causal windows, including neural warmup.

        No time compression, fabricated zeros, or relabelling of invalid raw.
        Dataset manifests must report excluded windows separately.
        """
        valid = np.asarray(self.track['valid']) & np.isfinite(self.track['values'])
        frame_ok = valid.any(1)
        return np.asarray([i for i, t in enumerate(self.ticks) if frame_ok[history_at(self.time, t)].all()], dtype=np.int64)

    def __getitem__(self, index):
        tick = self.ticks[index]
        ids = history_at(self.time, tick)
        end = ids[-1]
        valid = self.track['valid'][ids] & np.isfinite(self.track['values'][ids])
        if not valid.any(1).all():
            raise ValueError('empty temporal frame cannot be silently dropped')
        values = (self.track['values'][ids] - self.mean) / self.std
        targets = {}
        masks = {}
        for key, value in self.labels.items():
            if not key.startswith('target_'):
                continue
            name = key[7:]
            mask = self.labels['mask_' + name]
            y = value[end].copy()
            m = mask[end].copy()
            if name.endswith('_event'):
                selection = (self.time > tick - 0.01 + 1e-10) & (self.time <= tick + 1e-10)
                m = mask[selection].any(0)
                y = np.max(np.where(mask[selection], value[selection], 0.0), axis=0) if selection.any() else np.zeros_like(y)
            targets[name] = np.where(m, y, np.nan)
            masks[name] = m
        return dict(x=np.where(valid, values, 0.0).astype(np.float32), valid=valid, targets=targets, masks=masks, time_s=float(tick), native_indices=ids, latest_native_s=float(self.time[end]), source_uuid=self.meta['uuid'])

def train_statistics(episodes, sensor=DEFAULT_SENSOR):
    """Count native frames once per source/track; never fit on val/test."""
    seen = set()
    channels = sensor_definition(sensor)['layout']['count']
    count = np.zeros(channels)
    total = np.zeros(channels)
    sq = np.zeros(channels)
    semantic = None
    for e in episodes:
        if e['split'] != 'train':
            continue
        track = e.get('track_name', e.get('track'))
        path = e.get('track_path', e.get('path'))
        if track is None or path is None:
            raise ValueError('training statistics require an indexed track path/name')
        key = (e['uuid'], track)
        if key in seen:
            continue
        seen.add(key)
        from benchmark_v4.data.io import file_hash, fingerprint
        if e.get('track_sha256') and file_hash(path) != e['track_sha256']:
            raise ValueError('training track checksum changed')
        a = read_arrays(path)
        if e.get('sensor_id', sensor) != sensor:
            raise ValueError('cannot combine sensor identities in statistics')
        layout = canonical_layout(a['taxel_uv_m'], sensor)
        sig = (e['unit'], e['semantic'], fingerprint(np.asarray(a['taxel_uv_m']).tolist()))
        if semantic is None:
            semantic = sig
        if sig != semantic:
            raise ValueError('cannot combine quantities or layouts in statistics')
        ok = a['valid'] & np.isfinite(a['values'])
        x = np.where(ok, a['values'], 0.0)
        count += ok.sum(0)
        total += x.sum(0)
        sq += (x * x).sum(0)
    if (count == 0).any():
        raise ValueError('missing training coverage')
    mean = total / count
    std = np.sqrt(np.maximum(sq / count - mean * mean, 0.0))
    return dict(mean=mean, std=np.maximum(std, 1e-10), count=count)
