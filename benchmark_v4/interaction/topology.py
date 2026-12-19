"""Pad-local propagation with CAD boundary tests and conservative vector weights."""

from functools import lru_cache
import hashlib
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree, distance_matrix

# Slab 1x, h = 1.5 mm, Poisson ratio = 0.45.
LENGTH_M = 0.0015 * np.sqrt(0.5 * (1.0 - 0.45))


@lru_cache(maxsize=8)
def regions(path, channel):
    # A connection requires two active Voronoi regions sharing a voxel face
    # within the zero-level skin. No dilation of active regions into the rim.
    with np.load(path) as g:
        n = int(g["counts"][channel])
        owner = g["owner_ch"][channel]
        phi = g["field"][channel, ..., 0]
        ref = g["site_p"][channel, :n].astype(float)
        valid = (np.abs(phi) <= 0.9 * float(g["step"])) & (owner >= 0) & (owner < n)
    adjacent = np.zeros((n, n), dtype=bool)
    for axis in range(3):
        q = np.moveaxis(owner, axis, 0)
        b = np.moveaxis(valid, axis, 0)
        touch = b[1:] & b[:-1] & (q[1:] != q[:-1])
        adjacent[q[1:][touch], q[:-1][touch]] = True
    return (
        adjacent | adjacent.T,
        distance_matrix(ref, ref),
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def source_channel(robot, rigid, pad):
    if robot in ("op3", "o10"):
        return None
    if not rigid or robot == "m3025":
        return pad
    if robot == "leap":
        # The three long fingers share a fingertip. Palm and phalanges
        # are separate physical modules, without fingertip SDF ownership.
        return (1 if pad == 17 else 0) if pad >= 14 else None
    if robot in ("tesollo", "xhand1"):
        return int(pad == 0)  # wrap starts with thumb, pinch starts with index
    raise ValueError(robot)


def surface(sites, axes, robot, rigid, pad, assets):
    dist = distance_matrix(sites, sites)
    pitch = np.median(np.sort(dist, axis=1)[:, 1])
    angle = axes[:, 2] @ axes[:, 2].T > 0.5
    layout_neighbors = (dist > 0) & (dist < 1.38 * pitch) & angle
    ch = source_channel(robot, rigid, pad)
    info = {
        "pad": pad,
        "sites": len(sites),
        "before": connected_components(layout_neighbors, directed=False)[0],
    }
    if ch is None:
        adj = layout_neighbors
        info.update(source="local-layout")
    else:
        mask, ref, sha = regions(assets / (robot + "_sdf.npz"), ch)
        # Rigid and pinch coordinates differ by a mount transform. Check
        # congruence in channel order rather than assuming equal array sizes.
        np.testing.assert_allclose(dist, ref, atol=2e-7, rtol=0.0)
        adj = mask & angle
        info.update(source="cad-owner", channel=ch, sha256=sha)
    count, label = connected_components(adj, directed=False)
    info.update(components=count, isolated=int((~adj.any(1)).sum()), edges=int(adj.sum() // 2))
    w = adj / np.maximum(dist, 1.0e-10) ** 2
    ev, Q = np.linalg.eigh(np.diag(w.sum(1)) - w)
    H = (Q / np.cosh(LENGTH_M * np.sqrt(ev.clip(0)))) @ Q.T
    assert H.min() > -1e-10
    H[label[:, None] != label[None, :]] = 0
    H = H.clip(0)
    H /= H.sum(0)
    np.testing.assert_allclose(H.sum(0), 1.0, atol=1.0e-12, rtol=0.0)
    return (cKDTree(sites), pitch, H, label), info


def distribute(surf, x, f):
    tree, pitch, H, label = surf
    dist, idx = tree.query(x, k=min(4, len(H)))
    w = np.exp(-(dist**2 - dist[:, 0:1] ** 2) / (2 * (0.45 * pitch) ** 2))
    # Do not let the input interpolation bypass a CAD gap.
    w *= label[idx] == label[idx[:, :1]]
    w /= w.sum(1, keepdims=True)
    seed = np.stack(
        [np.bincount(idx.ravel(), weights=(w * v[:, None]).ravel(), minlength=len(H)) for v in f.T],
        1,
    )
    return H @ seed
