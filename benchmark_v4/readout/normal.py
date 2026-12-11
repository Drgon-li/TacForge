"""Frozen mappings and area operators, batched over time where geometry is fixed."""
import io
import json
from pathlib import Path
import time
import numpy as np
from scipy.sparse import csr_matrix
from benchmark_v4.readout.spatial import METHODS, map_values, local_config, weights
from benchmark_v4.data.io import publish_bytes, publish_json, file_hash

def surface(raw, ref):
    cfg = json.loads((Path(raw) / 'config.json').read_text())
    top = np.asarray(ref['top']).reshape(-1)
    tri = np.asarray(ref['surface_triangles'])
    if cfg['method'] == 'isaac_flex':
        remap = {int(v): i for i, v in enumerate(top)}
        try:
            tri = np.asarray([[remap[int(v)] for v in face] for face in tri])
        except KeyError as exc:
            raise ValueError('Isaac surface triangle outside declared top') from exc
    else:
        raise ValueError('undeclared surface topology convention')
    return (top, tri)

def derive(raw, out, continuum=True, verify_batch=False, sensor='universa80'):
    raw = Path(raw)
    out = Path(out)
    started = time.perf_counter()
    cfg = json.loads((raw / 'config.json').read_text())
    method = cfg['method']
    if not method.startswith('isaac_'):
        raise ValueError('Expected an Isaac/Newton source')
    st = dict(np.load(raw / 'native/state.npz'))
    ref = dict(np.load(raw / 'native/reference.npz'))
    uv = ref['taxel_uv_m']
    from benchmark_v4.data.reader import canonical_layout
    from benchmark_v4.data.sensor_contract import sensor_definition
    if cfg.get('sensor_id', sensor) != sensor:
        raise ValueError('raw sensor differs from selected layout')
    canonical_layout(uv, sensor)
    channels = len(uv)
    bounds = np.asarray(sensor_definition(sensor)['layout']['active_bounds_uv_m'])
    t = st['time_s']
    tracks = []
    timings = {}
    conservation = {}

    def save(name, values, unit, semantic, valid=None, **extra):
        values = np.asarray(values)
        mask = np.isfinite(values) if valid is None else np.broadcast_to(valid, values.shape) & np.isfinite(values)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, time_s=t, values=values, valid=mask, taxel_uv_m=uv, **extra)
        path = out / (name + '.npz')
        publish_bytes(path, buffer.getvalue())
        tracks.append(dict(name=name, path=path.name, unit=unit, semantic=semantic, sha256=file_hash(path)))
    co = dict(np.load(raw / 'native/contacts.npz')) if (raw / 'native/contacts.npz').exists() else None
    native_axis = np.zeros(len(t))
    source = []
    identity = np.zeros((len(t), channels))
    identity_available = 'spring_balls' in method
    rigid_identity_available = method == 'isaac_rigid' and sensor == 'universa80'
    rigid_identity = np.zeros((len(t), channels))
    static_force = None
    if co is not None:
        width = co['records'].shape[1]
        if width not in (23, 29):
            raise ValueError('undeclared contact export')
        for k, (a, b) in enumerate(zip(co['offsets'][:-1], co['offsets'][1:])):
            c = co['records'][a:b]
            xy = c[:, 1:3]
            f = -c[:, 6]
            normal = c[:, 11] if width == 23 else c[:, 8]
            native_axis[k] = f.sum()
            source.append((xy, f))
            if rigid_identity_available:
                ids = c[:,0].astype(int)
                if len(ids) and (ids.min()<0 or ids.max()>=channels):
                    raise ValueError('rigid BOX identity outside declared Universa80 sensor')
                rigid_identity[k]=np.bincount(ids,weights=f,minlength=channels)
            if identity_available:
                ids = c[:,0].astype(int)
                if len(ids) and (ids.min() < 0 or ids.max() >= channels):
                    raise ValueError('ball identity outside declared sensor')
                identity[k] = np.bincount(ids, weights=normal, minlength=channels)
    elif (raw / 'native/surface_force.npz').exists():
        sf = dict(np.load(raw / 'native/surface_force.npz'))
        forces = sf['sample_force_on_indenter_world_N'][:, :, 2].astype(np.float64)
        xy = np.einsum('ij,ijk->ik', ref['sample_weights'], ref['points_m'][ref['sample_ids']])[:, :2]
        source = [(xy, f) for f in forces]
        native_axis = forces.sum(1)
        static_force = (xy, forces)
    else:
        raise ValueError('no declared native force source')
    for name in METHODS:
        begin = time.perf_counter()
        mc = local_config(name, uv)
        if static_force is None:
            vals = np.asarray([map_values(xy, f, uv, config=mc, quantity='force')[0] for xy, f in source])
        else:
            xy, forces = static_force
            W = csr_matrix(weights(xy, uv, mc)[0])
            vals = (W.T @ forces.T).T
        timings[name + '_force_batch_s'] = time.perf_counter() - begin
        if static_force is not None and verify_batch:
            begin_ref = time.perf_counter()
            reference = np.asarray([map_values(xy, f, uv, config=mc, quantity='force')[0] for xy, f in source])
            timings[name + '_force_scalar_s'] = time.perf_counter() - begin_ref
            np.testing.assert_allclose(vals, reference, rtol=1e-12, atol=1e-12)
        error = float(abs(vals.sum(1) - native_axis).max())
        conservation[name] = error
        if error > 1e-08:
            raise ValueError('native force lost in ' + name)
        timings[name + '_force_s'] = time.perf_counter() - begin
        save(name + '_force', vals, 'N', 'native_axis_point_force_distribution')
    if identity_available:
        save('ball_identity_normal_force', identity, 'N', 'native_per_ball_contact_normal_magnitude_including_side_contacts')
    if rigid_identity_available:
        np.testing.assert_allclose(rigid_identity.sum(1),native_axis,rtol=1e-12,atol=1e-12)
        save('rigid_identity_axis_force',rigid_identity,'N','native_per_BOX_sensor_axis_force_by_authored_element_identity')
    if 'points_m' in st and 'top' in ref:
        top, tri = surface(raw, ref)
        rest = ref['points_m']
        surface_points = rest[top]
        disp = rest[None, top, 2] - st['points_m'][:, top, 2]
        for name in METHODS:
            begin = time.perf_counter()
            W = csr_matrix(weights(uv, surface_points[:, :2], local_config(name, uv))[0])
            vals = (W @ disp.T).T
            for i in range(len(t)) if verify_batch else sorted({0, len(t) // 2, len(t) - 1}):
                scalar = map_values(surface_points[:, :2], disp[i], uv, config=local_config(name, uv), quantity='displacement')[0]
                np.testing.assert_allclose(vals[i], scalar, rtol=1e-12, atol=1e-15)
            timings[name + '_displacement_s'] = time.perf_counter() - begin
            save(name + '_displacement', vals, 'm', 'native_material_normal_displacement_readout')
        if continuum:
            from benchmark_v4.readout.area import material_area_operator, average_displacement
            begin = time.perf_counter()
            op, area = material_area_operator(surface_points[:, :2], tri, uv, bounds)
            vals, valid = average_displacement(op, area, disp)
            timings['area_displacement_s'] = time.perf_counter() - begin
            save('area_displacement', vals, 'm', 'reference_material_area_average', valid=valid)
    if continuum and (raw / 'native/hydro_surface.npz').exists():
        from benchmark_v4.readout.continuum import sensitive_regions
        from benchmark_v4.readout.hydro_area import frame
        h = dict(np.load(raw / 'native/hydro_surface.npz'))
        cells = sensitive_regions(uv, bounds)
        vals = []
        outside = []
        begin = time.perf_counter()
        for k, (a, b) in enumerate(zip(h['offsets'][:-1], h['offsets'][1:])):
            ca, cb = co['offsets'][k:k + 2]
            v, d = frame(co['records'][ca:cb], h['triangles_m'][a:b], cells)
            o = d['uncovered_N']
            vals.append(v)
            outside.append(o)
        timings['native_area_s'] = time.perf_counter() - begin
        save('native_face_area_force', vals, 'N', 'native_solved_face_load_area_integral', uncovered_N=np.asarray(outside))
    result = dict(raw=str(raw), sensor_id=sensor, uuid=cfg.get('uuid', raw.name), tracks=tracks, mapping_timings_s=timings, point_force_conservation_max_N=conservation, wall_s=time.perf_counter() - started, semantics_mixed=False, temporal_filter=False, per_frame_normalization=False)
    publish_json(out / 'manifest.json', result)
    return result


def add_rigid_identity(raw, out):
    """Publish a new identity track beside existing mappings; never alter them."""
    raw,out=Path(raw),Path(out)
    cfg=json.loads((raw/'config.json').read_text())
    if cfg.get('sensor_id')!='universa80' or cfg['method']!='isaac_rigid':
        raise ValueError('only the one-BOX-per-taxel Universa80 fixture is admitted')
    for path,h in json.loads((raw/'hashes.json').read_text())['files'].items():
        if file_hash(raw/path)!=h:raise ValueError('source raw changed')
    ref=np.load(raw/'native/reference.npz');uv=ref['taxel_uv_m']
    from benchmark_v4.data.reader import canonical_layout
    canonical_layout(uv,'universa80')
    c=np.load(raw/'native/contacts.npz');t=np.load(raw/'native/state.npz')['time_s'];v=np.zeros((len(t),80))
    for k,(a,b) in enumerate(zip(c['offsets'][:-1],c['offsets'][1:])):
        rows=c['records'][a:b];ids=rows[:,0].astype(int)
        if len(ids) and (ids.min()<0 or ids.max()>=80):raise ValueError('invalid BOX ID')
        v[k]=np.bincount(ids,weights=-rows[:,6],minlength=80)
    name='rigid_identity_axis_force';buffer=io.BytesIO();np.savez_compressed(buffer,time_s=t,values=v,valid=np.isfinite(v),taxel_uv_m=uv)
    publish_bytes(out/(name+'.npz'),buffer.getvalue())
    receipt=dict(sensor_id='universa80',name=name,path=name+'.npz',unit='N',semantic='native_per_BOX_sensor_axis_force_by_authored_element_identity',
        raw=str(raw),raw_hashes_sha256=file_hash(raw/'hashes.json'),source_sha256=file_hash(Path(__file__)),values_sha256=file_hash(out/(name+'.npz')),
        four_existing_mappings_unchanged=True,reason='contact points on shared taxel boundaries do not define authored collider ownership')
    publish_json(out/'identity_manifest.json',receipt);return receipt
