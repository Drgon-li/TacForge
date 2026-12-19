# Third-party notices

TacForge-authored code and original example content are licensed under the [Apache License 2.0](LICENSE). The following third-party materials retain their own terms.

## Universa80 layout and reference colors

The 80 planar site coordinates and the reference metal and silicone RGB values come from the [Universa finger scene](https://github.com/tiplab/TipSim/blob/6a323daf4888ec3f0537ddc7d6d7675037c6e445/samples/tip/scene/universa_finger.xml). The source revision and scene digest are recorded in [sensor.json](benchmark_v4/assets/universa/sensor.json). The [upstream MIT license](https://github.com/tiplab/TipSim/blob/6a323daf4888ec3f0537ddc7d6d7675037c6e445/LICENSE) is reproduced verbatim in [LICENSE.layout](benchmark_v4/assets/universa/LICENSE.layout). Its exception concerns the upstream prebuilt tactile plugins. This distribution contains no upstream plugin binary.

## Universa housing and silicone

The simulations and rendered examples use two project-supplied CAD files. The expected filenames, SHA-256 digests and registration transforms are in [sensor.json](benchmark_v4/assets/universa/sensor.json). Both raw STL files are supplied separately by the asset provider. The public source tree and the examples attachment omit them.

| Required local file | Corresponding public reference |
| --- | --- |
| `benchmark_v4/assets/universa/housing.stl` | [Upstream finger housing](https://github.com/tiplab/TipSim/blob/6a323daf4888ec3f0537ddc7d6d7675037c6e445/samples/tip/assets/univesa_gripper/Finger.stl) |
| `benchmark_v4/assets/universa/silicone.stl` | [Upstream silicone](https://github.com/tiplab/TipSim/blob/6a323daf4888ec3f0537ddc7d6d7675037c6e445/samples/tip/assets/univesa_gripper/silicone.stl) |

The two upstream meshes have different file hashes from the corresponding simulation assets. These links document the public reference geometry. They do not establish redistribution terms for the supplied CAD or reproduce the recorded simulation.

## Rubber duck and sponge

The hollow duck [simulation mesh](benchmark_v4/deformable/assets/rubber_duck_toy.npz) and rendered duck use [Rubber Duck Toy](https://polyhaven.com/a/rubber_duck_toy) from Poly Haven under [CC0](https://polyhaven.com/license). TacForge adds the hollow interior, tetrahedral mesh, placement and simulation parameters. The sponge mesh is generated procedurally. Silicone contact tables are built locally from the separately supplied registered silicone asset. The recorded force samples contain no CAD meshes.

## External runtimes

The simulation uses separately installed [Isaac Sim](https://github.com/isaac-sim/IsaacSim), [Newton](https://github.com/newton-physics/newton), [Warp](https://github.com/NVIDIA/warp), [MuJoCo](https://github.com/google-deepmind/mujoco) and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp). Each runtime is distributed by its upstream project under its own terms.

## Actuators, fingertips, and hardware demonstrations

Hardware names and designs for M3025, XHAND1, LEAP Hand and XELA uSkin, Tesollo DG-5F and DEX-01, O10, OP3, DIGIT, DP-S2015 and the RM75 arm belong to their respective owners. The actuator module includes simulation adapters, local asset manifests and rendered demonstrations. Supply the original robot descriptions and geometry separately under the applicable terms. See the [actuator registry](benchmark_v4/configs/actuator_registry.json) and [usage guide](ACTUATORS.md).

## V4.2 actuator recordings

The [interaction module](benchmark_v4/interaction) includes three-axis simulation recordings of a sponge and a hollow duck. The compact arrays contain channel identifiers and simulated loads. Manufacturer meshes, robot descriptions, linkage code and derived device caches are excluded. The [actuator guide](ACTUATORS.md) lists the inputs needed to rerun contact. Asset preparation may use separately installed [Open3D](https://www.open3d.org/) or [trimesh](https://trimesh.org/).
