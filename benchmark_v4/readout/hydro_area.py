"""Read unreduced native face loads over existing candidate taxel polygons.

No new mechanics or spatial kernel: use the frozen polygon-overlap operator.
The per-face constant traction is a derived approximation to solved face load.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from benchmark_v4.data.provenance import sha256_file
from benchmark_v4.readout.continuum import sensitive_regions, overlap_operator, integrated_load_readout

def frame(contacts, triangles, cells, tolerance_m=1e-08):
    """Match native contacts to face centroids; reject ambiguous associations."""
    if not len(contacts):
        return (np.zeros(len(cells)), dict(max_match_error_m=0.0, uncovered_N=0.0, faces=0))
    if not len(triangles):
        raise ValueError('native load has no source face')
    distance, ids = cKDTree(triangles.mean(1)).query(contacts[:, 1:4])
    if distance.max() > tolerance_m or len(np.unique(ids)) != len(ids):
        raise ValueError('native force-to-face correspondence is invalid or ambiguous')
    source = triangles[ids, :, :2]
    overlap, area = overlap_operator(source, cells)
    values, outside = integrated_load_readout(overlap, area, -contacts[:, 6])
    return (values, dict(max_match_error_m=float(distance.max()), uncovered_N=float(outside), faces=len(ids)))

def export(episode):
    started = time.perf_counter()
    report = json.loads((episode / 'report.json').read_text())
    raw = Path(report['raw'])
    cfg = json.loads((raw / 'config.json').read_text())
    sensor = cfg['resolved_plan']['sensor']
    if report['method'] != 'isaac_hydroelastic' or sensor['hydroelastic']['reduce_contacts']:
        raise ValueError('requires unreduced Isaac/Newton hydro contacts')
    if sensor['mounting']['profile'] != 'same-fixed-local-host':
        raise ValueError('moving sensor frame is outside this adapter scope')
    dest = episode / 'readout_area_v1'
    if (dest / 'manifest.json').exists():
        manifest = json.loads((dest / 'manifest.json').read_text())
        if manifest['raw_hashes_sha256'] != sha256_file(raw / 'hashes.json'):
            raise ValueError('published area source changed')
        if manifest['values_sha256'] != sha256_file(dest / 'values.npz'):
            raise ValueError('published area values changed')
        return manifest
    for name, digest in json.loads((raw / 'hashes.json').read_text())['files'].items():
        if sha256_file(raw / name) != digest:
            raise ValueError('raw changed: ' + name)
    cs = dict(np.load(raw / 'native/contacts.npz'))
    hs = dict(np.load(raw / 'native/hydro_surface.npz'))
    ref = dict(np.load(raw / 'native/reference.npz'))
    time_s = np.load(raw / 'native/state.npz')['time_s']
    uv = ref['taxel_uv_m']
    extent = np.asarray(sensor['layout']['size_uvn_m'][:2])
    cells = sensitive_regions(uv, np.array([-extent / 2, extent / 2]))
    values = []
    diagnostics = []
    for k in range(len(time_s)):
        a, b = cs['offsets'][k:k + 2]
        c, d = hs['offsets'][k:k + 2]
        value, diagnostic = frame(cs['records'][a:b], hs['triangles_m'][c:d], cells)
        values.append(value)
        diagnostics.append(diagnostic)
    values = np.asarray(values)
    outside = np.array([d['uncovered_N'] for d in diagnostics])
    if np.max(np.abs(outside)) > 1e-08:
        raise ValueError('load outside declared pad polygons; retain diagnostics before acceptance')
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest / 'values.npz', values=values, valid=np.isfinite(values), time_s=time_s, taxel_uv_m=uv, uncovered_N=outside)
    manifest = dict(name='native_face_area_force', unit='N', semantic='derived_sensor_axis_force_from_native_solved_face_load', input='native solved contact force, associated one-to-one with native unreduced interface face', operation='piecewise constant per-face traction integrated by projected polygon overlap', cells='existing Voronoi candidate, clipped to declared pad footprint; not measured electrode polygons', source_model='no penalty proxy, smoothing kernel, renormalization or temporal filter', frame='fixed sensor, u=world X, v=world Y, outward normal=world +Z; compression=-Fz', scope='unreduced fixed-sensor Stage-1 pilot only; original four point mappings remain available', raw=str(raw), raw_hashes_sha256=sha256_file(raw / 'hashes.json'), source_sha256=sha256_file(Path(__file__)), overlap_source_sha256=sha256_file(Path(__file__).with_name('continuum.py')), values_sha256=sha256_file(dest / 'values.npz'), max_match_error_m=max((d['max_match_error_m'] for d in diagnostics)), max_uncovered_abs_N=float(abs(outside).max()), frames=len(values), wall_s=time.perf_counter() - started, diagnostics=diagnostics, material_calibrated=False, dynamics_feedback=False)
    (dest / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest
