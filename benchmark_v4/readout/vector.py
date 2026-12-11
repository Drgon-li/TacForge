"""Signed native force vectors -> conservative (taxel,u/v/n) readout.

Vectors are forces ON SENSOR in N. Sensor basis columns are (u,v,n) in
world coordinates, outward n; compressive normal load is -F_n. This module
does not invent shear from depth, displacement, slip velocity or mu*Fn.
"""
import io, json
from pathlib import Path
import numpy as np
from benchmark_v4.readout.spatial import METHODS, local_config, weights
from benchmark_v4.data.io import file_hash, publish_bytes, publish_json

def sensor_basis(value):
    b = np.asarray(value, dtype=np.float64)
    if b.shape != (3, 3) or not np.isfinite(b).all() or (not np.allclose(b.T @ b, np.eye(3), atol=1e-10, rtol=0)) or (not np.isclose(np.linalg.det(b), 1.0, atol=1e-10, rtol=0)):
        raise ValueError('sensor basis must be a finite proper orthonormal 3x3 matrix, with u/v/n columns')
    return b

def map_vectors(points_uv, force_world_N, taxel_uv, basis, mapping='nearest'):
    b = sensor_basis(basis)
    p = np.asarray(points_uv, dtype=np.float64)
    f = np.asarray(force_world_N, dtype=np.float64)
    taxel_uv = np.asarray(taxel_uv, dtype=np.float64)
    if p.shape != (len(f), 2) or f.ndim != 2 or f.shape[1] != 3:
        raise ValueError('source shape mismatch')
    if not np.isfinite(p).all() or not np.isfinite(f).all():
        raise ValueError('invalid native sample must not become zero contact')
    if not np.isfinite(taxel_uv).all() or taxel_uv.ndim != 2 or taxel_uv.shape[1] != 2:
        raise ValueError('invalid target geometry')
    if mapping not in METHODS:
        raise ValueError('unknown mapping')
    if len(f) == 0:
        return np.zeros((len(taxel_uv), 3), np.float64)
    w, _ = weights(p, taxel_uv, local_config(mapping, taxel_uv))
    local = f @ b
    values = w.T @ local
    np.testing.assert_allclose(values.sum(0), local.sum(0), rtol=1e-12, atol=1e-10)
    return values

def derive(raw, output, basis, origin_world_m, mapping='nearest', sensor='universa80'):
    raw = Path(raw)
    output = Path(output)
    b = sensor_basis(basis)
    origin = np.asarray(origin_world_m, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('explicit sensor origin required')
    cfg = json.loads((raw / 'config.json').read_text())
    if cfg['method'] not in ('isaac_rigid', 'isaac_spring_balls', 'isaac_flex', 'isaac_hydroelastic'):
        raise ValueError('unsupported: observation models do not provide native tangential force')
    if mapping == 'identity' and cfg['method'] != 'isaac_spring_balls':
        raise ValueError('identity requires native spring-ball element IDs')
    declared = json.loads((raw / 'hashes.json').read_text())['files']
    for name, h in declared.items():
        if file_hash(raw / name) != h:
            raise ValueError('raw hash mismatch: ' + name)
    state = dict(np.load(raw / 'native/state.npz'))
    ref = dict(np.load(raw / 'native/reference.npz'))
    t = state.get('sample_state_time_s', state['time_s'])
    uv = ref['taxel_uv_m']
    sources = []
    from benchmark_v4.data.reader import canonical_layout
    if cfg.get('sensor_id', sensor) != sensor:
        raise ValueError('raw sensor differs from selected layout')
    canonical_layout(uv, sensor)
    contacts = raw / 'native/contacts.npz'
    static_operator = None
    element_ids = []
    if contacts.exists():
        c = dict(np.load(contacts))
        records = c['records']
        offsets = c['offsets']
        if records.ndim != 2 or records.shape[1] not in (23,29):
            raise ValueError('undeclared native contact schema')
        if len(offsets) != len(t) + 1 or offsets[0] != 0 or offsets[-1] != len(records) or np.any(np.diff(offsets) < 0):
            raise ValueError('invalid ragged contact offsets')
        for a, z in zip(offsets[:-1], offsets[1:]):
            r = records[a:z]
            sources.append((((r[:, 1:4] - origin) @ b)[:, :2], r[:, 4:7]))
            if mapping == 'identity':
                ids = r[:, 0]
                if not np.isfinite(ids).all() or np.any(ids != np.floor(ids)) or np.any(ids < 0) or np.any(ids >= len(uv)):
                    raise ValueError('invalid native ball identity')
                element_ids.append(ids.astype(np.int64))
        semantic = 'derived_signed_sensor_basis_force_from_native_contact_vectors'
        if mapping == 'identity':
            semantic = 'native_per_element_contact_vector_in_declared_sensor_basis'
        position_semantic = 'current world contact position projected into declared fixed sensor frame'
    elif (raw / 'native/surface_force.npz').exists():
        sf = dict(np.load(raw / 'native/surface_force.npz'))
        force = -np.asarray(sf['sample_force_on_indenter_world_N'], dtype=float)
        xy = (np.einsum('ij,ijk->ik', ref['sample_weights'], ref['points_m'][ref['sample_ids']]) - origin) @ b
        if force.shape != (len(t), len(xy), 3):
            raise ValueError('area sample/time mismatch')
        sources = [(xy[:, :2], f) for f in force]
        if np.isfinite(xy).all():
            from scipy.sparse import csr_matrix
            static_operator = csr_matrix(weights(xy[:, :2], uv, local_config(mapping, uv))[0])
        semantic = 'derived_signed_sensor_basis_force_from_native_area_contact_extension'
        position_semantic = 'reference material quadrature position; already area-integrated sample forces, no second area factor'
    else:
        raise ValueError('unsupported: no native vector force channel')
    values = np.full((len(t), len(uv), 3), np.nan)
    valid = np.zeros_like(values, dtype=bool)
    invalid = []
    total = []
    for k, (p, f) in enumerate(sources):
        total.append((f @ b).sum(0))
        if not np.isfinite(p).all() or not np.isfinite(f).all():
            invalid.append(k)
            continue
        if mapping == 'identity':
            values[k] = 0.0
            np.add.at(values[k], element_ids[k], f @ b)
        else:
            values[k] = map_vectors(p, f, uv, b, mapping) if static_operator is None else static_operator.T @ (f @ b)
        np.testing.assert_allclose(values[k].sum(0), (f @ b).sum(0), rtol=1e-12, atol=1e-10)
        valid[k] = True
    data = dict(time_s=t, values_N=values, valid=valid, taxel_uv_m=uv, force_on_sensor_uvn_N=values, compressive_normal_N=-values[:, :, 2], tangential_uv_N=values[:, :, :2], native_resultant_uvn_N=np.asarray(total), sensor_basis_world=b, sensor_origin_world_m=origin)
    payload = io.BytesIO()
    np.savez_compressed(payload, **data)
    publish_bytes(output / 'vectors.npz', payload.getvalue())
    meta = dict(schema='tacforge.v4_vector_readout.v1', sensor_id=sensor, unit='N', components=['F_u', 'F_v', 'F_n'], force_side='on_sensor', normal_convention='n outward; compression=-F_n; no rectification of signed components', semantic=semantic, positions=position_semantic, mapping=mapping, array_shape=list(values.shape), time_source='native state sampling phase; contacts belong to recorded solve interval', frame_scope='sensor origin and basis are fixed in world coordinates for the entire recording', raw=str(raw.resolve()), source_uuid=cfg['uuid'], raw_hashes_sha256=file_hash(raw / 'hashes.json'), values_sha256=file_hash(output / 'vectors.npz'), invalid_frames=invalid, physical_validation='pending V4 tangential balance tests', native_raw_modified=False, unsupported=['hardware three-axis calibration', 'tangential compliance of normal-only response models'])
    publish_json(output / 'manifest.json', meta)
    return meta
