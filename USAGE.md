# TacForge Usage & Reproduction Guide

**English** | [简体中文](USAGE.zh-CN.md)

Back to: [README](README.md) · [Actuator Module](ACTUATORS.md) · [Third-Party Notices](THIRD_PARTY_NOTICES.md)

## V4.2 deformable objects and three-axis forces

| Goal | Guide | Included recordings |
| --- | --- | --- |
| Compare six tactile methods | [Universa80](benchmark_v4/deformable/README.md) | 18 records of sponge pressing and two-pad grasps of the sponge and hollow duck |
| Inspect actuator grasps | [Actuators](ACTUATORS.md) | 48 three-axis force recordings across six actuators and two objects |

The seven methods span two interfaces. In `benchmark_v4.deformable`, `all` runs five dynamics methods and the finite-thickness elastic kernel. The `benchmark_v4.interaction` module accepts `spring`, `hydro`, `sdf` and `object`. The last option computes the Object-centric readout from SDF contacts in the same run. See `interfaces` in the output of `python -m benchmark_v4.run list` for the supported methods.

The [Object-centric single-pad demos](https://drgon-li.github.io/TacForge/?deformable=object#deformable) are published separately on the website. The sponge uses recorded subcell loads, while the other three demos reconstruct contact forces from surface motion. The 18 pad recordings and 48 actuator recordings in this repository use only the sponge and hollow duck.

Run these offline checks from the repository root. To rerun physics, install the simulation runtime described below and supply the assets required by the corresponding guide.

```bash
python -m pip install -r requirements.txt
python -m benchmark_v4.run list
python -m benchmark_v4.interaction verify
python -m benchmark_v4.deformable.samples
python -m unittest benchmark_v4.interaction.test_readout
```

## Read one example

```python
from benchmark_v4.interaction import read

trial = read("xhand1", "duck", "hydro")
print(trial["force_uvn_N"].shape)   # (440, 240, 3)
print(trial["time_s"][199], trial["object_world_N"][199])
```

Each 5 ms sample gives a mean force in newtons. The array uses local tangents U and V and outward normal N. The object resultant uses world axes.

## Run a simulation

Use Python 3.12 with the Isaac Sim 6.0.1 environment, Newton 1.2.1, Warp 1.13.0 and CUDA. Install Open3D 0.19.0 for surface preprocessing. The GUI may stay closed.

For Universa80, place the [registered meshes](THIRD_PARTY_NOTICES.md) in `benchmark_v4/assets/universa/`. The solver needs `silicone.stl` and rendering also needs `housing.stl`. Check the assets and preview the planned run before solving.

```bash
python -m benchmark_v4.run doctor
python -m benchmark_v4.deformable duck all out/duck --dry-run
```

Follow the [pad guide](benchmark_v4/deformable/README.md) to prepare the pad and run the solver. For robot-specific layouts and kinematics, follow the [actuator guide](ACTUATORS.md). Use a new output directory for each run.
