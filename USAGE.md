# TacForge Usage & Reproduction Guide

**English** | [简体中文](USAGE.zh-CN.md)

Back to: [README](README.md) · [Actuator Module](ACTUATORS.md) · [Third-Party Notices](THIRD_PARTY_NOTICES.md)

## V4.2 deformable objects

The [sponge and rubber duck examples](benchmark_v4/deformable/README.md) ship in this repository. Run `python -m benchmark_v4.deformable.samples` to check all signals. The separate attachment below is for V4.1.

## Working with Universa80 Examples

**Offline viewing**: Extract `TacForge-V4.1-examples.zip` standalone and open `index.html` in a browser. No simulation runtime is required to play the bundled videos.

**With the source repository**: Place the matching `TacForge-V4.1-examples.zip` in the repository root and extract with `-n` so existing repository docs and licenses are preserved:

```bash
unzip -n TacForge-V4.1-examples.zip
```

**Local CAD assets**: Full physics reproduction and re-rendering require provider-supplied `housing.stl` and `silicone.stl`. Place both files in `benchmark_v4/assets/universa/` and run `python -m benchmark_v4.run doctor`; both `cad` entries should report `verified`. Expected digests and reference geometry details are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

To re-render a normal/tangent video pair from the bundled arrays and motion poses (requires NumPy, SciPy, Pillow, Matplotlib, and FFmpeg):

```bash
python -m benchmark_v4.tools.force_videos spring_balls grasp review_grasp
```

## Reading an Example Episode

Run the following commands from the repository root. Offline Python dependencies validated on Python 3.12 are listed in [requirements.txt](requirements.txt). Video encoding additionally requires `ffmpeg` on `PATH`.

```bash
python -m pip install -r requirements.txt
python -m benchmark_v4.v41 check-window examples/rigid/diagonal
python -m benchmark_v4.tools.check_examples
```

```python
from benchmark_v4.v41 import Episode

pad = Episode("examples/elastic/grasp/0")
force = pad.arrays["force_uvn_N"]   # [T, 80, 3], force on sensor in N
valid = pad.arrays["valid"]         # same shape as force
window = pad[0]["force_uvn_N"]      # [20, 80, 3]
print(pad.metadata["semantics"])     # estimated
```

Taxels are arranged in 10 rows × 8 columns with 0-based index `row * 8 + column`. The local right-handed frame is `(u, v, n)` with `n` pointing outward, so compressive normal load has negative `F_n`. Raw arrays are recorded at 200 Hz, and 100 Hz causal windows contain 20 frames spanning 190 ms. For bilateral grasp episodes, load `0` and `1` separately and transform using each pad's `basis_world` before summing resultants.

## Running Simulations

**Newton runtime**: Use a Python environment with Isaac Sim 6.0.1, Newton 1.2.1, Warp 1.13.0, and matching MuJoCo/MJWarp. USD scene export uses `pxr`; display mesh generation for probe heads also uses `trimesh`. Each output directory must be new.

```bash
python -m benchmark_v4.run doctor
python -m benchmark_v4.run capture --method isaac_rigid --head flat
python -m benchmark_v4.tools.friction_demos --method rigid --demo diagonal --output benchmark_v4/outputs/rigid_slide
python -m benchmark_v4.tools.friction_demos --method spring_balls --demo diagonal --device cpu --native-cpu --load-feedback --sensor-profile universa80_v41_k25k_zeta085_tc600us --output benchmark_v4/outputs/spring_slide
```

Reconstruct SDF and finite-thickness elastic estimates on the same spring-ball recording:

```bash
RAW=$(python -c 'import json; print(json.load(open("benchmark_v4/outputs/spring_slide/capture.json"))["raw"])')
python -m benchmark_v4.tools.flat_shear sdf "$RAW" benchmark_v4/outputs/sdf_slide
python -m benchmark_v4.tools.flat_shear elastic "$RAW" benchmark_v4/outputs/elastic_slide
```

Additional CLI entrypoints (pass `--help` for options):
- Continuum shear/torsion demos: `benchmark_v4.tools.continuum_friction`
- Rigid / spring-ball / hydroelastic bilateral grasp fixture: `benchmark_v4.physics.sdf_grasp_fixture`
- FEM bilateral grasp fixture: `benchmark_v4.physics.fem_grasp`
- Array export & window check: `benchmark_v4.v41`

**Proximity sensing** (Newton CPU sphere pass, 20 mm range; misses saved as `NaN` with false mask):

```bash
python -m benchmark_v4.tools.proximity_demo benchmark_v4/outputs/proximity
python -m benchmark_v4.tools.proximity_review benchmark_v4/outputs/proximity benchmark_v4/reports/proximity
```

## Actuators & Multi-Pose Grasping

Run `python -m benchmark_v4.actuators list` and `doctor` to inspect registered actuators and verify local assets. See [ACTUATORS.md](ACTUATORS.md) for `run`, `multipose`, and `tip` commands.

## License

TacForge-authored code and original example content are licensed under the [Apache License 2.0](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party notices and CAD asset terms.
