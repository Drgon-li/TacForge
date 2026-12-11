# TacForge

**English** | [简体中文](README.zh-CN.md)

TacForge is a tactile and proximity simulation framework built on Isaac Sim and Newton. It provides 3-axis tactile array readout and outward-normal proximity sensing across single tactile pads, two-finger grippers, and dexterous hands.

[Usage & Reproduction](USAGE.md) · [Actuator Module](ACTUATORS.md) · [Third-Party Notices](THIRD_PARTY_NOTICES.md) · Paper (Coming soon)

<a href="media/single-l.mp4"><img src="media/single-l.gif" width="600" alt="Single-pad tactile and proximity simulation preview"></a>

*Single-pad preview showing synchronized proximity sensing and 3-axis contact force readout under sliding and torsion. Click to open the video.*

## Simulation Methods

| Method | Force / Response Source |
| --- | --- |
| Rigid Multi-Box | Native solver contact forces assigned by collider identity |
| Spring Balls | Native per-sphere contact forces with axial spring DOFs |
| Continuum FEM | Volumetric elastomer deformation with surface contact load projection |
| Hydroelastic | Distributed hydroelastic contact tractions integrated over the array |
| SDF Contact Patch | Geometric penetration and tangential history readout (plus online rigid-contact SDF for actuators) |
| Finite-Thickness Elastic | Bottom-clamped linear compliance kernel over finite elastomer thickness |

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
