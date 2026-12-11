"""V4.1 backend-neutral contact-to-array interface. SI units throughout.

Inputs are forces ON THE SENSOR. A basis has u/v/outward-n as columns.
Local surface friction and pad-plane shear remain distinct quantities.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ArrayFrame:
    force_uvn_N: np.ndarray
    moment_at_taxel_uvn_Nm: np.ndarray
    contact_friction_uvn_N: np.ndarray
    surface_normal_force_uvn_N: np.ndarray
    contact_mask: np.ndarray
    valid: np.ndarray
    outside_force_uvn_N: np.ndarray
    outside_moment_about_origin_uvn_Nm: np.ndarray
    source_wrench_uvn: np.ndarray
    semantics: str


def contact_array(*, points_world_m, force_on_sensor_world_N, normals_world,
                  taxel_ids=None, taxel_points_world_m, origin_world_m, basis_world,
                  semantics, contact_torques_world_Nm=None, allocation_weights=None):
    """Conservative identity assignment; pre-integrated N inputs, no area factor.

Taxel id -1 represents a contact outside the array. Preserve within-taxel
moments so shifting a contact force to the taxel centre does not erase torque.
Malformed/missing native records must be rejected upstream, not encoded as [];
an empty, successfully queried contact set is a valid zero response.
"""
    if semantics not in ('native', 'estimated'):
        raise ValueError('Declare native or estimated force provenance')
    p, f, n = (np.asarray(v, dtype=float) for v in
               (points_world_m, force_on_sensor_world_N, normals_world))
    if taxel_ids is None and allocation_weights is None:
        raise ValueError('Declare native identity or a conservative area allocation')
    if taxel_ids is not None and allocation_weights is not None:
        raise ValueError('Choose exactly one allocation rule')
    ids = np.asarray(taxel_ids) if taxel_ids is not None else np.full(len(f),-1,dtype=int)
    taxels, origin, R = (np.asarray(v, dtype=float) for v in
                         (taxel_points_world_m, origin_world_m, basis_world))
    tau = np.zeros_like(f) if contact_torques_world_Nm is None else np.asarray(contact_torques_world_Nm, float)
    count = len(ids)
    if (p.shape != (count, 3) or f.shape != p.shape or n.shape != p.shape or tau.shape != p.shape
            or taxels.shape != (80, 3) or origin.shape != (3,) or R.shape != (3, 3)
            or ids.shape != (count,) or ids.dtype.kind not in 'iu'
            or np.any((ids < -1) | (ids >= 80))):
        raise ValueError('Invalid contact-array shape or identity')
    if not all(np.isfinite(v).all() for v in (p, f, n, tau, taxels, origin, R)):
        raise ValueError('Invalid contacts are not zero contact')
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-10, rtol=0) or np.linalg.det(R) < 0:
        raise ValueError('Expected a right-handed orthonormal sensor basis')
    if not np.allclose(np.linalg.norm(n, axis=1), 1., atol=1e-6, rtol=0):
        raise ValueError('Expected unit local contact normals')
    normal_force = n*np.einsum('ij,ij->i', f, n)[:, None]
    moments = np.cross(p-origin, f) + tau
    if allocation_weights is None:
        fields = [np.zeros((80, 3)) for _ in range(4)]
        force, moment, friction, normal = fields
        inside = ids >= 0
        for field, values in ((force, f), (friction, f-normal_force), (normal, normal_force)):
            np.add.at(field, ids[inside], (values @ R)[inside])
        np.add.at(moment, ids[inside],
                  (np.cross(p[inside]-taxels[ids[inside]], f[inside])+tau[inside]) @ R)
        outside_force = f[~inside].sum(0) @ R
        outside_moment = moments[~inside].sum(0) @ R
        mask = np.bincount(ids[inside], minlength=80) > 0
    else:
        from scipy.sparse import issparse
        W=allocation_weights if issparse(allocation_weights) else np.asarray(allocation_weights,float)
        values=W.data if issparse(W) else W
        total_weights=np.asarray(W.sum(axis=0)).ravel()
        if (W.shape!=(80,count) or not np.isfinite(values).all() or np.any(values<0)
                or np.any(total_weights>1+1e-10)):
            raise ValueError('Area allocation must preserve nonnegative fractions without duplication')
        outside=1-total_weights
        force=W@(f@R)
        friction=W@((f-normal_force)@R)
        normal=W@(normal_force@R)
        moment=W@(moments@R)-np.cross((taxels-origin)@R,force)
        outside_force=outside@(f@R)
        outside_moment=outside@(moments@R)
        mask=np.asarray(W.sum(axis=1)).ravel()>0
    source = np.r_[f.sum(0) @ R, moments.sum(0) @ R]
    reconstructed = np.r_[force.sum(0)+outside_force,
        (np.cross((taxels-origin) @ R, force)+moment).sum(0)+outside_moment]
    np.testing.assert_allclose(reconstructed, source, atol=1e-12, rtol=1e-10)
    return ArrayFrame(force, moment, friction, normal, mask, np.ones((80, 3), bool),
                      outside_force, outside_moment, source, semantics)


def causal_window(time_s, force_uvn_N, valid, *, end_index, frames=20):
    """Exact 200 Hz native -> 100 Hz causal samples, no averaging/interpolation."""
    t, force, mask = np.asarray(time_s), np.asarray(force_uvn_N), np.asarray(valid)
    if (len(t) < 1 or t.ndim != 1 or force.shape != (len(t), 80, 3)
            or mask.shape != force.shape or mask.dtype != np.bool_
            or not np.isfinite(t).all() or frames < 1):
        raise ValueError('Invalid native window inputs')
    if not np.allclose(np.diff(t), .005, atol=1e-9, rtol=0):
        raise ValueError('V4.1 native contract requires 200 Hz')
    if not isinstance(end_index, (int, np.integer)) or end_index % 2 or not 0 <= end_index < len(t):
        raise ValueError('end_index must be on the fixed 100 Hz phase')
    first = end_index-2*(frames-1)
    if first < 0:
        raise ValueError('Insufficient causal history; no zero padding')
    idx = np.arange(first, end_index+1, 2)
    if np.any(mask[idx] & ~np.isfinite(force[idx])):
        raise ValueError('A valid force component is nonfinite')
    return dict(time_s=t[idx].copy(), force_uvn_N=force[idx].copy(), valid=mask[idx].copy())
