"""Shared tetrahedra, area-exact pressure loading and small-strain reference."""
import itertools
import numpy as np
SIZE = np.array([0.0192, 0.0273, 0.0015])

def geometry(grid):
    nx, ny, nz = grid
    x = np.array(list(itertools.product(np.linspace(-SIZE[0] / 2, SIZE[0] / 2, nx), np.linspace(-SIZE[1] / 2, SIZE[1] / 2, ny), np.linspace(0, SIZE[2], nz))))

    def idx(a):
        return (a[0] * ny + a[1]) * nz + a[2]
    tet = []
    for a in itertools.product(range(nx - 1), range(ny - 1), range(nz - 1)):
        for perm in itertools.permutations(range(3)):
            q = np.array(a)
            v = [idx(q)]
            for axis in perm:
                q = q.copy()
                q[axis] += 1
                v.append(idx(q))
            if np.linalg.det((x[v[1:]] - x[v[0]]).T) < 0:
                v[1], v[2] = (v[2], v[1])
            tet.append(v)
    tet = np.asarray(tet)
    faces = {}
    for t in tet:
        for f in itertools.combinations(t, 3):
            key = tuple(sorted(f))
            faces[key] = faces.get(key, 0) + 1
    top = np.array([f for f, n in faces.items() if n == 1 and np.all(abs(x[list(f), 2] - SIZE[2]) < 1e-10)])
    bottom = abs(x[:, 2]) < 1e-10
    rim = bottom & ((abs(abs(x[:, 0]) - SIZE[0] / 2) < 1e-10) | (abs(abs(x[:, 1]) - SIZE[1] / 2) < 1e-10))
    vol = np.linalg.det(np.stack([x[tet[:, k]] - x[tet[:, 0]] for k in (1, 2, 3)], axis=2)) / 6
    assert np.all(vol > 0)
    mass = np.bincount(tet.ravel(), weights=np.repeat(vol * 1100 / 4, 4), minlength=len(x))
    return (x, tet, top, bottom, rim, vol, mass)
