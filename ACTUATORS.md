# Three-axis forces during deformable grasping

[简体中文](ACTUATORS.zh-CN.md) · [Overview](README.md) · [Recording index](benchmark_v4/interaction/samples/index.json)

## Inspect a recording

Install the [Python dependencies](requirements.txt) at the repository root. Offline inspection requires no device assets or GPU.

```bash
python -m benchmark_v4.interaction verify
python -m unittest benchmark_v4.interaction.test_readout
```

```python
from benchmark_v4.interaction import read

a = read("op3", "sponge", "spring")
force = a["force_uvn_N"]                    # 440 × 160 × 3
hand = a["object_world_N"]                  # 440 × 3
print(a["time_s"][199], hand[199, 2])       # vertical support in N at 1.00 s
```

| Key | Actuator | Recorded sites | Local asset subdirectory |
| --- | --- | ---: | --- |
| `op3` | OmniPicker3 | 160 | `op3/vendor/op3_flex121/assets` |
| `m3025` | M3025 | 154 | `m3025` |
| `xhand1` | XHAND1 | 240 | `xhand1` |
| `o10` | O10 | 34 | `o10/omnihand_isaacsim/assets` |
| `leap` | LEAP + uSkin | 60 | `leap_uskin` |
| `tesollo` | Tesollo DG-5F + DEX-01 | 1480 | `tesollo_dex01` |

The counts cover the two surfaces used for the pinch. Choose `sponge` or `duck`. Choose `spring` for spring balls, `hydro` for pressure columns, `sdf` for distance-field contact or `object` for Object-centric readout with SDF dynamics.

## Force conventions

- `time_s` gives the end of each 5 ms averaging window from 0.005 to 2.200 s. The viewer displays mN. Each half-speed video frame shows the last of four windows. The chart follows a fixed site with the highest mean force magnitude during 0.90–1.42 s.
- `force_uvn_N` is the reaction on each site in newtons. U and V are local tangents. N points outward and compression is usually negative. `pad_index` identifies the pad and `global_ids` preserves the hardware channel IDs. Rotate vectors into a common frame before summing them.
- `object_world_N` is the force applied by the hand to the object in world axes, with Z up. It excludes gravity and table support. The three contact methods negate the summed world pad reactions and store local rim loads in `rim_uvn_N`. The Object-centric readout accumulates loads at the application points on the object, separating sensing and housing contributions. Moving frames require substep transforms.

## Object-centric

Use the SDF contact recorder to obtain both readouts in one simulation.

```python
import numpy as np
from benchmark_v4.interaction import read

a = read("op3", "sponge", "object")
active = a["active_object_net_world_N"]
rim = a["rim_object_net_world_N"]
np.testing.assert_allclose(active + rim, a["object_world_N"], atol=1e-10, rtol=0)
```

- The Object-centric readout assigns reactions to up to four nearby sites on the same connected region, then propagates loads through a compliant layer. Adjacency comes from the CAD surface or from the layout for OP3 and O10. The default uses 1× lateral stiffness, 1.5 mm thickness and Poisson ratio 0.45. Column-normalized weights preserve the resultant. Local forces are estimates.
- `object_moment_com_Nm` uses the object center of mass at the end of the window. `unresolved_hand_moment_pad_Nm` retains the active-surface reaction moment lost when moving forces to site centers. Both are in N·m. See [reconstruction](benchmark_v4/interaction/object_side.py) and [layer propagation](benchmark_v4/interaction/topology.py).

## Checks and limitations

The 48 recordings cover 36 dynamics cases and 12 derived readouts. The underlying grasps passed lift, placement and momentum checks. No reversal candidates were flagged during transport at 0.90–1.42 s. Contact and release still contain candidates. The index reports `air_events` for sites and pads on the base methods and for reconstructed sites in the Object-centric readout. `array_events` counts site candidates over the full trial. The maximum `hold_error_pct` was 0.734%, comparing the mean vertical support of the underlying grasp against object weight over 0.92–0.98 s and 1.34–1.42 s.

Each combination has one example. Prescribed kinematics drive the actuator while Newton and Warp advance the free object. Joint feedback, hardware accuracy and success under random grasps remain untested. Offline verification checks file and signal consistency. Reproducing the physics requires the following setup.

**Within and across runs**　Across 12 Object-centric records, the largest norm of the sum of force and reaction on a pad in the same run was 0.72 µN. The SDF and instrumented SDF examples use the same contact law and come from separately archived runs. Their object forces differ by up to 2.66 mN on one axis for OP3 with the duck at 0.875 s. For frame-level comparisons use `raw.npz` and `object.npz` from one `object` run.

## Run with local assets

Use Newton 1.2.1, Warp 1.13.0 and CUDA as described in [Setup](USAGE.md). Some adapters also require MuJoCo, Open3D or trimesh. Supply the corresponding robot description, meshes, layout and kinematics. OP3 requires the URDF, OBJ meshes and `linkage_kinematics.py`. O10 requires `hand.usda`, `hand.json` and `joint_limits.json`. Tesollo also requires a matching `tesollo_kinematics.npz` in the cache directory before preparation. Only use trusted local assets. Device files and caches are supplied separately under their [respective terms](THIRD_PARTY_NOTICES.md).

```bash
export TACTILE_ASSETS=/path/to/actuator-assets
export TACTILE_CACHE=/path/to/local-cache
python -m benchmark_v4.interaction prepare op3
python -m benchmark_v4.interaction run op3 duck spring out/op3-duck
python -m benchmark_v4.interaction run op3 duck object out/op3-duck-object
```

Use a new output directory. Each run produces `run.json` and `raw.npz`. The `object` option also captures `contacts.npz` during the SDF run and writes a separate `object.npz`. Compact recordings omit substep contacts and raw geometry.
