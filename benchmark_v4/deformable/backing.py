"""Read the bonded elastic layer from co-moving SDF subcell impulses."""

import numpy as np
from pathlib import Path
import argparse, json, hashlib
from time import perf_counter
from .layer import Influence


def operator(path):
    if path.exists():
        with np.load(path) as z:
            return z["op"]
    layer = Influence(0.00075, 4)
    u, v = np.meshgrid((np.arange(32) - 15.5) * 0.000625, (np.arange(40) - 19.5) * 0.000625)
    uv = np.c_[u.ravel(), v.ravel()]
    tri = layer.find(*uv.T)
    assert tri.min() >= 0
    node = layer.faces[tri]
    st = np.einsum("ijk,ik->ij", layer.inverse[tri], uv - layer.xy[node[:, 0]])
    b = np.c_[1 - st.sum(1), st]
    assert b.min() >= -1.0e-10
    op = np.einsum("ia,iajk->ijk", b, layer.kernel.reshape(-1, 3, 483)[node]).reshape(-1, 483)
    np.testing.assert_allclose(
        op[:, :243].reshape(-1, 81, 3).sum(1), np.tile(np.eye(3), (1280, 1)), atol=2e-8
    )
    np.savez_compressed(path, op=op)
    return op


def derive(parent, output, op):
    if output.exists():
        raise FileExistsError(output)
    start = perf_counter()
    meta = json.loads((parent / "run.json").read_text())
    assert meta["method"] == "sdf"
    inp = parent / "raw.npz"
    with np.load(inp) as z:
        F = z["force_uvn_N"]
        num, nf = F.shape[:2]
        cells = z["subcell_N"].astype(float).reshape(num, nf, 10, 4, 8, 4, 3)
        delta = F.reshape(num, nf, 10, 8, 3) - cells.sum((3, 5))
        assert np.max(abs(delta)) < 1e-5
        # Resolve floating-point summation differences between the GPU per-cell and
        # subcell accumulators, retaining native impulse exactly in each cell.
        weights = np.linalg.norm(cells, axis=-1)
        wsum = weights.sum((3, 5), keepdims=True)
        weights /= np.maximum(wsum, 1.0e-30)
        cells += weights[..., None] * delta[:, :, :, None, :, None, :]
        np.testing.assert_allclose(cells.sum((3, 5)).reshape(F.shape), F, atol=1.0e-12)
        response = cells.reshape(num * nf, -1) @ op
        load = response[:, :243].reshape(num, nf, 81, 3)
        err = float(abs(load.sum(2) - F.sum(2)).max())
        assert err < 1.0e-9
        output.mkdir(parents=True)
        np.savez_compressed(
            output / "raw.npz",
            force_uvn_N=load[:, :, :80],
            rim_uvn_N=load[:, :, 80],
            top_input_N=F,
            time_s=z["time_s"],
            taxel_uv_m=z["taxel_uv_m"],
            displacement_uvn_m=response[:, 243:].reshape(F.shape),
        )
    meta.update(
        method="elastic",
        parent=parent.name,
        parent_sha256=hashlib.sha256(inp.read_bytes()).hexdigest(),
        coupling="observation_only",
        force="bonded backing reaction transmitted from sensing region, N UVN, 5 ms mean",
        pad_E_Pa=1e6,
        pad_nu=0.45,
        pad_spacing_m=0.00075,
        layers=4,
        source="SDF sensing region 0.625 mm subcell impulses, outer load excluded",
        readout_s=perf_counter() - start,
        solver="static FE influence operator on SDF history",
        max_accumulation_delta_N=float(abs(delta).max()),
        max_balance_error_N=err,
    )
    (output / "run.json").write_text(json.dumps(meta, indent=2))
    print(output, err, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    args = p.parse_args()
    op = operator(args.cache)
    for folder in args.paths:
        derive(folder, folder.parent / (folder.name + "_elastic"), op)
