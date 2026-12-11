"""Verify the bundled Universa80 arrays, engineering examples and proximity data."""
import json
from pathlib import Path

import numpy as np

from benchmark_v4.data.io import file_hash
from benchmark_v4.data.sensor_asset import cad_status, validate_asset
from benchmark_v4.data.sensor_contract import sensor_definition
from benchmark_v4.paths import ROOT
from benchmark_v4.readout.vector80.v41_export import Episode
from benchmark_v4.tools.proximity_review import verify


def check_examples():
    root = ROOT.parent
    rows = json.loads((root / "examples/samples.json").read_text())
    methods = {"rigid", "spring_balls", "flex", "hydroelastic", "sdf", "elastic"}
    if sorted((r["method"], r["action"]) for r in rows) != sorted(
        (m, action) for m in methods for action in ("diagonal", "yaw", "grasp")
    ):
        raise ValueError("Incomplete example matrix")
    definition = sensor_definition()
    assets = cad_status(definition)
    if 'hash_mismatch' in assets.values():
        raise ValueError('Universa80 mesh hash mismatch')
    if all(state == 'verified' for state in assets.values()):
        validate_asset(definition)
    pad_count = frames = windows = 0
    for row in rows:
        grasp = row["action"] == "grasp"
        estimated = row["method"] in {"sdf", "elastic"}
        if len(row["pads"]) != (2 if grasp else 1):
            raise ValueError("Incorrect pad count")
        support = None
        for pad in row["pads"]:
            episode = Episode(root / pad)
            a, meta = episode.arrays, episode.metadata
            f, t = a["force_uvn_N"], a["time_s"]
            if (not a["valid"].all() or meta["method"].removeprefix("isaac_") != row["method"]
                    or meta["semantics"] != ("estimated" if estimated else "native")
                    or meta["coupling_mode"] != ("observation_only" if estimated else "source_dynamic")):
                raise ValueError(f"Incorrect provenance or invalid sample at {pad}")
            total = f.sum(1) + a["outside_force_uvn_N"]
            if "source_wrench_uvn" in a:
                np.testing.assert_allclose(total, a["source_wrench_uvn"][:, :3], atol=1e-10)
            for i in range(len(episode)):
                np.testing.assert_array_equal(episode[i]["force_uvn_N"], f[2*i:2*i+39:2])
            if grasp:
                vertical = -(total @ a["basis_world"].T)[:, 2]
                if support is None:
                    support, clock = vertical.copy(), t.copy()
                else:
                    np.testing.assert_array_equal(clock, t)
                    support += vertical
            else:
                plateaus = row["plateaus_s"]
                if row["action"] == "diagonal":
                    signal = (total[:, 0] + total[:, 1]) / np.sqrt(2)
                else:
                    signal = a["estimated_yaw_moment_Nm"] if estimated else a["source_wrench_uvn"][:, 5]
                signs = [np.median(signal[(t >= lo + .015) & (t < hi - .01)]) for lo, hi in plateaus]
                if not signs[0] > 0 > signs[1] or abs(total[t >= t[-1] - .045]).max() > 1e-5:
                    raise ValueError(f"Reversal or release check failed at {pad}")
            frames += len(t)
            windows += len(episode)
            pad_count += 1
        if grasp:
            np.testing.assert_allclose(support[(clock >= 1.2) & (clock < 1.95)], .0981, atol=.000981, rtol=0)
    folder = root / "examples/proximity"
    meta = json.loads((folder / "capture.json").read_text())
    if file_hash(folder / "episode.npz") != meta["array_sha256"]:
        raise ValueError("Changed proximity data")
    with np.load(folder / "episode.npz", allow_pickle=False) as data:
        metrics = verify(data, meta)
    return dict(cad=assets, actions=len(rows), pads=pad_count, pad_frames=frames, windows=windows,
                proximity_queries=metrics["rays_tested"], hit_mask_mismatches=metrics["hit_mask_mismatches"])


if __name__ == "__main__":
    print(json.dumps(check_examples(), indent=2))
