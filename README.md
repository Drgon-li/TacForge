# TacForge · V4.2

**English** · [简体中文](README.zh-CN.md)　｜　[Interactive demo](https://drgon-li.github.io/TacForge/) · [Paper](https://arxiv.org/abs/2612.16464) · [Setup](USAGE.md) · [Actuators](ACTUATORS.md)

TacForge simulates touch and proximity with Isaac Sim and Newton. V4.2 records two tangential force components and one normal component per taxel on deformable objects. The sponge shows broad compression. The hollow rubber duck shows how loads shift over curved surfaces during a grasp.

## Seven tactile simulation methods

| Sponge · Continuum FEM | Hollow duck · Hydroelastic |
| :---: | :---: |
| [![Sponge contact](media/deformable-sponge.jpg)](media/deformable-sponge.mp4) | [![Duck contact](media/deformable-duck.jpg)](media/deformable-duck.mp4) |

Each of the 80 Universa80 taxels reports two tangential components and one normal component. During a reversal, first look for taxels that remain compressed, then watch when their shear arrows change direction.

| Method | How it computes three-axis force | What to watch |
| --- | --- | --- |
| Rigid Multi-Box | Integrates contact forces on the exposed faces of 80 rigid tiles. | Load transfer as the contact patch crosses tile boundaries. |
| Spring Balls | Sums reactions on four spherical caps per spring-loaded slider. | Which taxels engage as a narrow feature crosses the caps and gaps. |
| Continuum FEM | Solves deformation on a tetrahedral mesh and distributes loads by material contact area. Deformable scenes also solve the object mesh. | How the contact patch spreads as the pad and object compress each other. |
| Hydroelastic | Integrates distributed pressure and stick-slip friction over the patch. Deformable scenes use pressure columns. | Changes in pressure and shear as a curved surface presses and turns. |
| SDF Contact Patch | Estimates penetration from signed distance and computes friction from tangential contact history. | Local shear during sticking, sliding and reversal. |
| Finite-Thickness Elastic Kernel | Applies SDF loads to a compliant layer model to estimate reactions at the fixed backing. | How a given surface load spreads to nearby taxels. |
| Object-centric | Reconstructs pad reactions from contact forces on the object and their locations. A compliant layer distributes them across taxels. | How the object load divides between the sensing region and the housing. |

[Compare methods](https://drgon-li.github.io/TacForge/#methods) · [Object-centric single-pad demos](https://drgon-li.github.io/TacForge/?deformable=object#deformable) · [Reproduce and inspect the signals](benchmark_v4/deformable/README.md)

In the deformable examples, the first five methods each advance the dynamics. The elastic kernel reuses the SDF trajectory. The Object-centric actuator examples use SDF contact records and the reference lateral stiffness (1×). Both readouts estimate local taxel forces. Each clip has a fixed scale of its own. For quantitative comparisons, use the arrays in newtons under matched conditions.

Choose **Object-centric** in the [interactive demo](https://drgon-li.github.io/TacForge/#results) and select a taxel beneath the sponge to follow the three force components through a reversal. This recording has no proximity channel, so the left map shows shear magnitude.

**Reading the examples**　All [18 deformable contact recordings](benchmark_v4/deformable/samples/checks.json) passed motion and force-balance checks. The full-trajectory signal stability check passed for 4 of 6 sponge presses, 4 of 6 sponge grasps and 0 of 6 hollow duck grasps. Check for transients at contact and release using the [screening criteria](benchmark_v4/deformable/README.md) before using these signals for training.

## Follow the load through a grasp

| OP3 · Sponge · Spring Balls | XHAND1 · Hollow duck · Hydroelastic |
| :---: | :---: |
| [![Grasping a sponge](media/op3-sponge-spring.jpg)](media/op3-sponge-spring.mp4) | [![Grasping a duck](media/xhand1-duck-hydro.jpg)](media/xhand1-duck-hydro.mp4) |

Choose a method in the [actuator comparison](https://drgon-li.github.io/TacForge/#actuator-compare). Open a video and pause during lift to inspect three-axis loads.

The [48 recordings](benchmark_v4/interaction/samples) cover OP3, M3025, XHAND1, O10, LEAP + uSkin and Tesollo DG-5F + DEX-01. Each actuator interacts with both objects using spring balls, hydroelastic columns and SDF. Fingers follow prescribed trajectories while the object responds freely.

Select **Object-centric** for the remaining 12 readouts of the sponge and hollow duck grasps. They use SDF contact dynamics and record loads on the sensing region and the surrounding housing separately.

## Read the recordings offline

Use Python 3.12 at the repository root. The recordings require no GPU or vendor CAD.

```bash
python -m pip install -r requirements.txt
python -m benchmark_v4.run list
python -m benchmark_v4.interaction verify
python -m benchmark_v4.deformable.samples
```

```python
from benchmark_v4.interaction import read

trial = read("xhand1", "duck", "object")
force = trial["force_uvn_N"]        # (440, 240, 3), local U, V, N
support = trial["object_world_N"][:, 2]  # vertical hand force on the object in N
```

Each 200 Hz sample averages the previous 5 ms. The local normal points outward, so compression usually gives a negative reading. Taxel frames may differ. These signals have no hardware calibration. Motion checks and signal transients are reported separately.

TacForge code and original examples use [Apache-2.0](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for asset terms.
