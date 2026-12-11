"""Coordinate-derived grid; channels never permuted to please the CNN."""
import json
import numpy as np
from benchmark_v4.data.provenance import hash_json, sha256_file

def grid_layout(uv):
    uv = np.asarray(uv, float)
    if uv.ndim != 2 or uv.shape[1] != 2 or (not np.isfinite(uv).all()):
        raise ValueError('invalid coordinates')
    u = np.unique(np.round(uv[:, 0], 9))
    v = np.unique(np.round(uv[:, 1], 9))[::-1]
    col = np.argmin(abs(uv[:, 0, None] - u), axis=1)
    row = np.argmin(abs(uv[:, 1, None] - v), axis=1)
    if len(set(zip(row, col))) != len(uv):
        raise ValueError('duplicate grid cell')
    reconstructed = np.column_stack((u[col], v[row]))
    if np.max(abs(reconstructed - uv)) > 1e-09:
        raise ValueError('not an exact coordinate grid')
    return dict(channel_to_row=row.tolist(), channel_to_col=col.tolist(), height=len(v), width=len(u), uv_m=uv.tolist(), layout_id=hash_json(uv.tolist()), holes=len(u) * len(v) - len(uv), pitch_uv_m=[float(np.median(np.diff(u))), float(-np.median(np.diff(v)))])

