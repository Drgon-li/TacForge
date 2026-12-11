"""Native Isaac contact vectors and conservative Universa80 readout."""
from functools import lru_cache
from pathlib import Path
import json

import numpy as np
from scipy.sparse import diags
from scipy.spatial import cKDTree

from benchmark_v4.data.io import file_hash
from benchmark_v4.data.sensor_contract import sensor_definition, taxel_uv_m
from benchmark_v4.readout.continuum import overlap_operator, refined_triangles, sensitive_regions


UV = taxel_uv_m()
BOUNDS = np.array(sensor_definition()['layout']['active_bounds_uv_m'])
PITCH = .0025


def read(path):
    return json.loads(Path(path).read_text())


def load(path, *keys):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in (keys or archive.files) if key in archive.files}


def source_raw(episode):
    raw = Path(read(episode/'report.json')['raw'])
    if read(raw/'COMPLETE.json')['status'] != 'CAPTURE_COMPLETE':
        raise ValueError(f'Incomplete source {raw}')
    for name, expected in read(raw/'hashes.json')['files'].items():
        if file_hash(raw/name) != expected:
            raise ValueError(f'Changed source {raw/name}')
    np.testing.assert_array_equal(load(raw/'native/reference.npz','taxel_uv_m')['taxel_uv_m'], UV)
    return raw


def cells_of(points):
    ij = np.floor((points - BOUNDS[0]) / PITCH).astype(np.int64)
    # The footprint is closed on its upper boundaries.
    ij = np.clip(ij, (0, 0), (7, 9))
    indices = ij[...,0] + 8 * ij[...,1]
    return np.where(((points>=BOUNDS[0]) & (points<=BOUNDS[1])).all(axis=-1), indices, -1)


def accumulate(indices, forces, count=80):
    output = np.zeros((count, 3))
    np.add.at(output, indices, forces)
    return output


@lru_cache(maxsize=1)
def cells():
    return sensitive_regions(UV, BOUNDS)


@lru_cache(maxsize=2)
def fem_operator(vertices_bytes):
    """The three Gauss samples in each refined subtriangle are summed first."""
    vertices = np.frombuffer(vertices_bytes, '<f8').reshape(-1,3,3)
    sub = np.einsum('sij,fjk->fsik',refined_triangles(),vertices[...,:2]).reshape(-1,3,2)
    weights, area = overlap_operator(sub,cells())
    return weights @ diags(np.divide(1.,area,out=np.zeros_like(area),where=area>1e-24))


def fem_weights(ref):
    ids = ref['sample_ids'].reshape(-1,48,3)
    np.testing.assert_array_equal(ids, np.broadcast_to(ids[:,:1],ids.shape))
    vertices = ref['points_m'][ids[:,0]]
    xyz = vertices[:, :, :3]
    a = np.linalg.norm(np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]),axis=1)*.5
    np.testing.assert_allclose(ref['sample_area_m2'], np.repeat(a/48,48), rtol=2e-6,atol=1e-16)
    gauss = np.array([[2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]])
    local = np.einsum('qi,sij->sqj',gauss,refined_triangles()).reshape(48,3)
    np.testing.assert_allclose(ref['sample_weights'].reshape(-1,48,3),
                               np.broadcast_to(local,ids.shape),rtol=0,atol=1e-7)
    return fem_operator(vertices.astype('<f8').tobytes())


def hydro_frame(positions, forces, faces):
    if len(positions) != len(faces):
        raise ValueError('Face and contact counts differ')
    if not len(faces):
        return np.zeros((80,3)), np.zeros(3)
    centroids = faces.mean(1)
    if np.max(np.linalg.norm(centroids-positions,axis=1))>1e-8:
        error, ids = cKDTree(centroids).query(positions)
        if error.max()>1e-8 or len(np.unique(ids))!=len(ids):
            raise ValueError('No unique contact-to-face match')
        faces = faces[ids]
    uv = faces[...,:2]
    # Most faces lie wholly within one taxel. Only boundary faces are clipped.
    indices = cells_of(uv)
    regular = (indices[:,0]>=0) & (indices==indices[:,:1]).all(1)
    side1, side2 = uv[:,1]-uv[:,0], uv[:,2]-uv[:,0]
    projected = np.abs(side1[:,0]*side2[:,1] - side1[:,1]*side2[:,0])*.5
    if np.any((projected<=1e-24) & (np.linalg.norm(forces,axis=1)>1e-15)):
        raise ValueError('Loaded face has degenerate projection')
    result = accumulate(indices[regular,0], forces[regular])
    crossing = (~regular) & (projected>1e-24)
    outside = np.zeros(3)
    if np.any(crossing):
        overlap, area = overlap_operator(uv[crossing], cells())
        result += overlap @ (forces[crossing] / area[:,None])
        missed = 1. - np.asarray(overlap.sum(axis=0)).ravel()/area
        outside = missed @ forces[crossing]
    return result, outside


def vector(raw, method, time_s):
    cfg = read(raw/'config.json')
    folder = raw/'native'
    keys = ('time_s','sample_state_time_s','native_time_s','pad_force_on_indenter_world_N',
            'M','qacc','qfrc_bias','qfrc_actuator','qfrc_applied','qfrc_passive',
            'other_constraints_excluded','actual_position_m','qfrc_constraint')
    state = load(folder/'state.npz',*keys)
    if 'sample_state_time_s' in state:
        sample_time = state['sample_state_time_s']
        step_start = state['time_s']
    elif method=='flex':
        sample_time = time_s
        step_start = sample_time - float(cfg['scenario']['dt_s'])
    else:
        sample_time = time_s
        step_start = time_s
    np.testing.assert_array_equal(time_s,state.get('sample_state_time_s',state['time_s']))
    reference_basis = np.eye(3)
    ref = load(folder/'reference.npz')
    result = np.zeros((len(time_s),80,3))
    outside = np.zeros((len(time_s),3))
    total = np.zeros_like(outside)
    wrench = np.zeros_like(outside)
    per_frame_method = []
    check_method = dict(rigid='native BOX identity',spring_balls='native taxel identity',
                        flex='reference subtriangle area integration',hydroelastic='unreduced face area integration')[method]
    if method=='flex':
        W = fem_weights(ref)
        fraction = 1.-np.asarray(W.sum(axis=0)).ravel()
    if method=='hydroelastic':
        hydro = load(folder/'hydro_surface.npz','triangles_m','offsets')
    packed = (folder/'contacts.npz').exists()
    if packed:
        contact = load(folder/'contacts.npz','records','offsets')
        rows, offsets = contact['records'], contact['offsets']
        if rows.shape[1] not in (23,29) or len(offsets)!=len(time_s)+1 or offsets[0]!=0 or offsets[-1]!=len(rows):
            raise ValueError('Unsupported Isaac contact table or clock')
    else:
        if method!='flex':
            raise ValueError('Missing contact vectors')
        forces = load(folder/'surface_force.npz','sample_force_on_indenter_world_N')['sample_force_on_indenter_world_N']
        if forces.shape!=(len(time_s),len(ref['sample_ids']),3):
            raise ValueError('FEM sampling shape differs from reference')
    for i in range(len(time_s)):
        track = check_method
        if not packed:
            force = -forces[i].astype(float)
            subtotal = force.reshape(-1,3,3).sum(1)
            total[i] = force.sum(0)
        else:
            frame = rows[offsets[i]:offsets[i+1]]
            force = np.asarray(frame[:,4:7],dtype=float)
            if not np.isfinite(frame[:,:7]).all():
                raise ValueError('Invalid native contact export')
            total[i] = force.sum(0)
            wrench[i] = np.cross(frame[:,1:4]-state['actual_position_m'][i], force).sum(0)
            indices = frame[:,0].astype(np.int64)
            if method in ('rigid','spring_balls','flex'):
                capacity = len(ref['sample_ids']) if method=='flex' else 80
                if np.any(indices<0) or np.any(indices>=capacity) or np.any(frame[:,0]!=indices):
                    raise ValueError('Contact element ID outside verified layout')
                if method=='flex':
                    subtotal = accumulate(indices//3,force,W.shape[1])
                else:
                    result[i] = accumulate(indices,force)
            else:
                faces = hydro['triangles_m'][hydro['offsets'][i]:hydro['offsets'][i+1]]
                try:
                    result[i], outside[i] = hydro_frame(frame[:,1:4],force,faces)
                except ValueError:
                    ids = cells_of(frame[:,1:3])
                    result[i] = accumulate(ids[ids>=0],force[ids>=0])
                    outside[i] = force[ids<0].sum(0)
                    track = 'native point-force fallback'
        if method=='flex':
            result[i] = W @ subtotal
            outside[i] = fraction @ subtotal
        per_frame_method.append(track)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite force')
    np.testing.assert_allclose(result.sum(1)+outside,total,rtol=1e-9,atol=1e-8)
    data = dict(time_s=time_s,force_sample_time_s=sample_time,step_start_s=step_start,
                step_end_s=step_start+float(cfg['scenario']['dt_s']),force_uvn_N=result,
                valid=np.isfinite(result),taxel_uv_m=UV,sensor_basis_world=reference_basis,
                outside_array_uvn_N=outside,source_total_uvn_N=total)
    metrics = dict(mapping=check_method, fallback_frames=per_frame_method.count('native point-force fallback'),
                   force_closure_max_N=float(np.abs(result.sum(1)+outside-total).max()))
    data['area_readout_valid'] = np.asarray([m!='native point-force fallback' for m in per_frame_method])
    if 'M' in state:
        balance = (np.einsum('tij,tj->ti',state['M'],state['qacc']) + state['qfrc_bias']
                   -state['qfrc_actuator'] -state['qfrc_applied']-state['qfrc_passive'])
        reference = -balance[:,:3]
        eligible = np.asarray(state['other_constraints_excluded'],bool)
        bound = np.maximum(1e-5,.01*np.abs(reference))
        errors = np.abs(reference-total)
        checked = np.isfinite(reference) & eligible[:,None]
        good = (errors<=bound) & checked
        data.update(independent_reference_uvn_N=reference,independent_reference_valid=good,
                    force_balance_eligible=checked,source_moment_on_sensor_about_tool_Nm=wrench)
        closure = total+state['qfrc_constraint'][:,:3]
        metrics.update(balance_checked_per_axis=checked.sum(0).tolist(),
                       balance_fail_per_axis=(checked & ~good).sum(0).tolist(),
                       balance_max_abs_per_axis_N=np.max(errors,axis=0).tolist(),
                       solver_constraint_difference_per_axis_N=np.max(np.abs(closure),axis=0).tolist())
    return data, metrics
