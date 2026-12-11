"""Optional spatial readout. No physics feedback, temporal filtering, or raw edits.

V2 algorithms/parameters; arbitrary taxel count (including 80 and 92).
Extensive values such as force conserve their signed sum. Intensive values such
as displacement use target-normalized interpolation and do not conserve sums.
"""
from dataclasses import asdict, dataclass
import numpy as np
METHODS = ('nearest', 'idw4', 'gaussian', 'wendland')

@dataclass(frozen=True)
class MappingConfig:
    method: str = 'nearest'
    k: int = 4
    power: float = 2.0
    epsilon_m: float = 0.00025
    sigma_m: float = 0.0024
    cutoff_sigma: float = 3.0
    radius_m: float = 0.0048
    profile: str = 'legacy_v2'
    metric_scale_uv: tuple = (1.0, 1.0)
    idw_taper: bool = False

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f'unknown mapping: {self.method}')
        if not isinstance(self.k, int) or isinstance(self.k, bool) or self.k < 1:
            raise ValueError('k must be a positive integer')
        if not all((np.isfinite(x) and x > 0 for x in (self.power, self.epsilon_m, self.sigma_m, self.cutoff_sigma, self.radius_m))):
            raise ValueError('mapping scales must be finite and positive')
        if len(self.metric_scale_uv) != 2 or not all((np.isfinite(x) and x > 0 for x in self.metric_scale_uv)):
            raise ValueError('metric_scale_uv must contain two positive scales')

    def metadata(self):
        return dict(version='v3-spatial-readout-2', **asdict(self), empty_support='nearest fallback, matching V2', availability='derived', changes_physics=False, conservation='force sum only; no moment or support-area conservation')

def local_config(method, taxel_uv_m):
    """Uncalibrated locality candidate, scaled to the declared array pitch.

    Legacy defaults remain reproducible. Distances in the local candidate are
    anisotropic: each axis is scaled by its pitch. No material spread is added.
    """
    if method == 'nearest':
        return MappingConfig(method=method, profile='resistive_local_candidate_v1')
    uv = points(taxel_uv_m)
    pitches = []
    for axis in range(2):
        levels = np.unique(np.round(uv[:, axis], 9))
        steps = np.diff(levels)
        steps = steps[steps > 1e-08]
        if not len(steps):
            raise ValueError('local profile requires a 2D array with known pitch')
        pitches.append(float(np.median(steps)))
    p = min(pitches)
    return MappingConfig(method=method, epsilon_m=0.05 * p, sigma_m=0.3 * p, cutoff_sigma=3.0, radius_m=1.25 * p, profile='resistive_local_candidate_v1', metric_scale_uv=tuple((x / p for x in pitches)), idw_taper=True)

def points(x):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2 or (not np.isfinite(a).all()):
        raise ValueError('coordinates must be finite [N,2] metres')
    return a

def weights(rows_uv_m, cols_uv_m, config):
    """Each row distributes to columns; returns weights and fallback flags."""
    a, b = (points(rows_uv_m), points(cols_uv_m))
    a = a / np.asarray(config.metric_scale_uv)
    b = b / np.asarray(config.metric_scale_uv)
    if config.profile != 'legacy_v2' and config.method != 'nearest' and len(b):
        origin = b[0].copy()
        a = a - origin
        b = b - origin
    if not len(b):
        raise ValueError('destination must not be empty')
    d = np.sqrt(np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T, 0))
    w = np.zeros_like(d)
    fallback = np.zeros(len(a), dtype=bool)
    if config.method == 'nearest':
        w[np.arange(len(a)), np.argmin(d, axis=1)] = 1
    elif config.method == 'idw4':
        k = min(config.k, len(b))
        ids = np.argpartition(d, k - 1, axis=1)[:, :k]
        if config.idw_taper:
            ids = np.argsort(np.round(d, 12), axis=1, kind='stable')[:, :k]
        row = np.arange(len(a))[:, None]
        w[row, ids] = 1 / np.maximum(d[row, ids], config.epsilon_m) ** config.power
        if config.idw_taper:
            q = d / config.radius_m
            w *= np.where(q < 1, (1 - q) ** 4 * (4 * q + 1), 0)
    elif config.method == 'gaussian':
        w = np.exp(-0.5 * (d / config.sigma_m) ** 2)
        w[d > config.sigma_m * config.cutoff_sigma] = 0
    else:
        q = d / config.radius_m
        w = np.where(q < 1, (1 - q) ** 4 * (4 * q + 1), 0)
    sums = w.sum(1)
    fallback = sums <= 0
    if fallback.any():
        w[np.flatnonzero(fallback), np.argmin(d[fallback], axis=1)] = 1
    return (w / w.sum(1, keepdims=True), fallback)

def map_values(source_uv_m, values, target_uv_m, *, config=None, quantity='force'):
    """Map one frame [N] or [N,C], preserving independent pad calls.

    Pass config=None to preserve existing native representation (no remap).
    Use quantity='force' for extensive integrated force, 'displacement' or
    'pressure' for intensive point samples. Pressure integration requires an
    explicit area first; this function does not invent areas or contacts.
    """
    src, dst = (points(source_uv_m), points(target_uv_m))
    v = np.asarray(values, dtype=np.float64)
    if v.ndim not in (1, 2) or len(v) != len(src) or (not np.isfinite(v).all()):
        raise ValueError('values must be finite [N] or [N,C]')
    if quantity not in ('force', 'displacement', 'pressure'):
        raise ValueError('declare force, displacement, or pressure semantics')
    if config is None:
        return (v.copy(), dict(availability='native_passthrough', coordinates_uv_m=src.copy()))
    if not len(dst):
        raise ValueError('target must not be empty')
    if not len(src):
        if quantity != 'force':
            raise ValueError('intensive field unavailable: no native samples')
        return (np.zeros((len(dst),) + v.shape[1:]), dict(availability='derived', source_total=0.0, fallback_count=0))
    if quantity == 'force':
        w, fb = weights(src, dst, config)
        out = w.T @ v
        diagnostics = dict(source_total=v.sum(axis=0), mapped_total=out.sum(axis=0), conservation_error=out.sum(axis=0) - v.sum(axis=0))
    else:
        w, fb = weights(dst, src, config)
        out = w @ v
        diagnostics = {}
    return (out, dict(config.metadata(), quantity=quantity, fallback_count=int(fb.sum()), **diagnostics))
