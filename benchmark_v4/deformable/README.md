# Deformable contact · V4.2

[简体中文](README.zh-CN.md) · [Watch the examples](https://drgon-li.github.io/TacForge/#deformable) · [Recorded checks](samples/checks.json) · [Method settings](protocols.json)

## Read the signals

Run the following from the repository root with Python 3.12 and NumPy. The [18 compact recordings](samples) contain numeric arrays. They work without CUDA, Newton or sensor CAD.

```bash
python -m benchmark_v4.deformable.samples
```

```python
from benchmark_v4.deformable.samples import read

data = read("duck", "fem")
f = data["force_uvn_N"]                       # (440, 2, 80, 3)
compression = -f[:, 0, :, 2].sum(axis=1)     # N, first pad, sensing region
print(data["time_s"][198], compression[198])
```

| Scene | Geometry and motion | Samples at 200 Hz |
| --- | --- | --- |
| `sponge` | Rounded 24 × 24 × 32 mm elastic block, two-finger pick and place | 440 × 2 pads |
| `duck` | Hollow rubber duck with sealed cavity, two-finger pick and place | 440 × 2 pads |
| `press` | Bonded 18 × 20 × 20 mm sponge, press, reverse shear, twist, tilt and repeat | 500 × 1 pad |

Each sample is the mean reaction on a pad over the preceding 5 ms, ending at `time_s`. Local axes are u, v and outward normal n. Compression gives negative Fn. `taxel_uv_m` contains 80 local positions in metres. `rim_uvn_N` is separate from the array. For the elastic kernel this field is the backing reaction outside the array due to sensing-region loads. `displacement_uvn_m` is provided only for the elastic kernel. The website shows each pad example with its own color scale. The actuator viewer uses a separate set of [recordings](../../ACTUATORS.md).

## Reproduce

Use the [Newton environment](../../USAGE.md) with CUDA, Newton 1.2.1, Warp 1.13.0 and the repository Python dependencies. The contact code uses Newton's semi-implicit solver internals. Install Open3D 0.19.0 for preprocessing. Provide the registered `benchmark_v4/assets/universa/silicone.stl` locally. See [asset requirements](../../THIRD_PARTY_NOTICES.md). The simulation uses the Python runtime without launching the Isaac Sim GUI.

```bash
python -m benchmark_v4.deformable duck all out/duck --dry-run
python -m benchmark_v4.deformable.prepare
python -m benchmark_v4.deformable.pad_check --device cpu
python -m benchmark_v4.deformable sponge elastic out/sponge
python -m benchmark_v4.deformable duck fem out/duck
python -m benchmark_v4.deformable press all out/press
```

The dry run needs only Python. Preparation builds the silicone SDF, column heights and tetrahedral pad under `benchmark_v4/outputs/deformable/pad`. Use a new destination for each run. Each method writes `raw.npz`, `run.json` and `audit.json`. Inspect the flags in the audit even if the command exits successfully. Keep assertions enabled. Use `all` for five dynamics runs and one derived readout.

| Key | Contact and readout |
| --- | --- |
| `box` | Integrate forces over 80 rigid top faces at CAD-dependent heights. Sidewalls are omitted. |
| `spring` | Four 0.625 mm radius caps per axial slider. Spring stiffness 25 kN/m. Passive stops are separate. |
| `sdf` | Interpolate a 75 µm silicone distance grid. Penetration and tangential contact history generate forces on the object. |
| `hydro` | Custom pressure columns integrate projected loads and stick-slip friction. The rim uses the CAD distance field. |
| `fem` | Advance tetrahedral pads and object together. Partition forces by material overlap. The moving-frame pad omits base acceleration terms. |
| `elastic` | Use SDF subcell loads in a static linear elastic layer with bonded backing, E = 1 MPa, ν = 0.45. Writes `sdf_elastic` alongside `sdf` without changing the trajectory. |

The five contact models use custom Warp integration. Only pad bases follow prescribed motion. During the grasp, the object moves under gravity, contact and table support. The sponge uses a homogeneous material. The duck's spring run lowers 34 mm, the others 26.5 mm. Release trajectories therefore differ. No articulated robot feedback or hardware calibration is implied.

## Render a new run

Add the registered `housing.stl`, Numba, OpenCV, Matplotlib, Pillow and FFmpeg with libx264. Use a fresh output directory. Add `--preview` for one frame. The renderer uses recorded surface nodes and reference pad geometry. It displays 200 Hz data at 60 fps. Compact samples lack the full scene geometry needed for rendering.

```bash
python -m benchmark_v4.deformable.render out/duck/fem out/duck-video
```

## Interpretation

All 12 pick-and-place recordings and six press recordings passed the operation and force-balance checks. Elastic inherits its motion and balance from SDF and has a separate load conservation check. None of the 12 lost finger loading during the table-free interval. The 0.90–1.42 s carry window contains no flagged taxel reversals.

The stricter full-record screen passed **4/6 sponge grasps, 0/6 duck grasps and 4/6 press tests**. It checks hold variation, loss of contact, release residue, balance and local or whole-pad reversals. The reversal detector flags consecutive force changes with negative dot product when both magnitudes exceed 0.1 mN plus 5% of the peak for that channel. A flag merits inspection during contact transitions. It does not establish a solver failure. These are individual examples for each setting. See [audit code](audit.py) for the time windows and [recorded events](samples/checks.json) for the exact times.
