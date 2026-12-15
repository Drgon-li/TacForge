# TacForge

**English** | [简体中文](README.zh-CN.md)

TacForge is a tactile and proximity simulation framework built on Isaac Sim and Newton. It provides 3-axis tactile array readout and outward-normal proximity sensing across single tactile pads, two-finger grippers, and dexterous hands.

[Interactive Website](https://drgon-li.github.io/TacForge/) · [Paper (arXiv)](https://arxiv.org/abs/2612.16464) · [Usage & Reproduction](USAGE.md) · [Actuator Module](ACTUATORS.md) · [Third-Party Notices](THIRD_PARTY_NOTICES.md)

<a href="media/single-l.mp4"><img src="media/single-l.gif" width="600" alt="Single-pad tactile and proximity simulation preview"></a>

*Single-pad preview showing synchronized proximity sensing and 3-axis contact force readout under sliding and torsion. Click to open the video.*

## V4.2 · Deformable contact

[Compare the six methods](https://drgon-li.github.io/TacForge/#deformable) · [Run the examples](benchmark_v4/deformable/README.md) · [Download 200 Hz samples](benchmark_v4/deformable/samples)

| Sponge · SDF | Hollow rubber duck · Two-body FEM |
| :---: | :---: |
| [![Sponge lift and transfer](media/deformable-sponge.jpg)](media/deformable-sponge.mp4) | [![Rubber duck lift and transfer](media/deformable-duck.jpg)](media/deformable-duck.mp4) |

Two moving pads grip, lift, translate and release a free object. A single-pad test on a bonded sponge isolates normal loading, shear, twist and tilt. Each pad reports three force components at 80 taxels. The included recordings work without CAD files or a GPU.

| Method | Deformable-object model | Array readout |
| --- | --- | --- |
| Rigid Multi-Box | 80 fixed tiles sampled from the silicone surface | Integrated load on each top face |
| Spring Balls | Four caps on each spring-loaded slider | Reaction on each group of caps |
| Two-Body FEM | Deformable pads and object | Contact loads split by material area |
| Hydroelastic Columns | Pressure on the projected surface with stick-slip friction | Integrated normal and tangential loads |
| SDF Contact Patch | Signed distance to the pad drives contact forces on the object | Local surface reactions |
| Finite-Thickness Elastic | Bonded linear layer driven by the SDF trajectory | Estimated backing loads and displacements |

Five methods advance contact dynamics. The elastic kernel reuses the SDF run. For rigid-object and actuator workflows see [Usage](USAGE.md) and [Actuators](ACTUATORS.md).

## Multi-Actuator Previews

TacForge includes modular adapters for articulated grippers, dexterous hands, and standalone fingertips (see [ACTUATORS.md](ACTUATORS.md)):

- **M3025** (2-finger gripper): [Preview video](media/m3025-spring_balls.mp4)
- **LEAP + uSkin** (dexterous hand): [Preview video](media/leap-hydroelastic.mp4)
- **XHAND1** (5-finger hand): [Preview video](media/xhand1-hydroelastic.mp4)

Additional adapters cover **Tesollo DG-5F + DEX-01**, **O10**, **OP3**, **DIGIT**, and **DP-S2015** using locally supplied assets.

## Quick Start

Install offline reader/validation dependencies (Python 3.12):

```bash
python -m pip install -r requirements.txt
python -m benchmark_v4.run doctor
python -m benchmark_v4.actuators list
python -m benchmark_v4.actuators doctor
```

For full simulation setup (Isaac Sim / Newton / Warp / MuJoCo) and local asset configuration, see [USAGE.md](USAGE.md) and [ACTUATORS.md](ACTUATORS.md).

## License

TacForge-authored code and original examples are licensed under the [Apache License 2.0](LICENSE). Third-party notices and asset terms are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
