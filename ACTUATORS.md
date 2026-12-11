# TacForge Actuator Module (`benchmark_v4.actuators`)

**English** | [简体中文](ACTUATORS.zh-CN.md)

This module packages **Spring Balls (`spring_balls`)**, **Hydroelastic (`hydroelastic`)**, and **Plain Rigid + Online CAD-SDF (`online_sdf`)** tactile simulation behind a standalone CLI entrypoint [`benchmark_v4/actuators/`](benchmark_v4/actuators/__init__.py), covering 6 grippers/dexterous hands and 3 standalone fingertips. All physics runs in Newton with strictly local relative asset paths and zero external network dependencies.

Back to: [README](README.md) · [Usage Guide](USAGE.md) · [Third-Party Notices](THIRD_PARTY_NOTICES.md)

## Simulation Methods

| Method | Physics Backend | Readout Semantics | Coupling Mode | Parent Trajectory Required |
| --- | --- | --- | --- | --- |
| `spring_balls` | Newton `SolverMuJoCo` CPU | Native contact force (200 Hz: 5 ms impulse average for XHAND1 / O10 / Tesollo; instantaneous 5 ms samples for M3025 / LEAP / OP3 / fingertips / multipose) | `two_way_dynamic` | No |
| `hydroelastic` | Newton `HydroelasticSDF` + `MJWarp` GPU | Native distributed surface load (200 Hz: 5 ms impulse average for M3025 / LEAP / O10 / Tesollo / multipose; instantaneous 5 ms samples for XHAND1 / OP3 / fingertips) | `two_way_dynamic` | No |
| `online_sdf` | Newton `SolverMuJoCo` CPU plain rigid | Estimated 3-axis force (200 Hz 5 ms window average; in-process CAD/geometry SDF query with per-cell surface-normal Coulomb cone allocation) | `online_one_way_readout` | **No** (`parent_method: null`) |

**Conventions & Disclosures**:

- All methods report force on the sensor (`force_side: on_sensor`) with negative normal component under compression (`compression_sign: negative_F_n`).
- All actuator and fingertip runs mark `physical_calibration: false`; outputs capture contact location, direction, and relative variation, while cross-method absolute amplitude comparison requires hardware calibration.
- `online_sdf` evaluates tactile distributions in-process alongside plain rigid dynamics with zero dependence on a hydroelastic or spring-ball parent trajectory.
- `xhand1` and `o10` share structural housing/shell collision surfaces alongside their sensing pads; readouts preserve honest sensor-surface contact attribution.

## Supported Actuators & Fingertips

Full machine-readable registry: [actuator_registry.json](benchmark_v4/configs/actuator_registry.json).

### Articulated Actuators (6)

| ID | Name | Type | Pads / Channels | Actions | Methods | Asset Manifest |
| --- | --- | --- | --- | --- | --- | --- |
| `m3025` | M3025 2-Finger Gripper | Gripper | 2 / 154 | Cylinder grasp, 4 multi-pose Box/T-Block grasps | `spring_balls` / `hydroelastic` / `online_sdf` | [spec.json](benchmark_v4/assets/actuators/m3025/spec.json) |
| `xhand1` | XHAND1 5-Finger Hand | Dexterous hand | 5 / 600 | Cylinder grasp | `spring_balls` / `hydroelastic` / `online_sdf` | [spec.json](benchmark_v4/assets/actuators/xhand1/spec.json) |
| `leap_uskin` | LEAP + uSkin Hand | Dexterous hand | 18 / 368 | In-palm cylinder hold | `spring_balls` / `hydroelastic` / `online_sdf` | [spec.json](benchmark_v4/assets/actuators/leap_uskin/spec.json) |
| `tesollo_dex01` | Tesollo DG-5F + DEX-01 | Dexterous hand | 5 / 3700 | Cylinder grasp (requires `pxr`) | `spring_balls` / `hydroelastic` / `online_sdf` | [spec.json](benchmark_v4/assets/actuators/tesollo_dex01/spec.json) |
| `o10` | O10 5-Finger Hand | Dexterous hand | 6 / 167 | Cylinder grasp (requires `pxr`) | `spring_balls` / `hydroelastic` / `online_sdf` | [spec.json](benchmark_v4/assets/actuators/o10/spec.json) |
| `op3` | OP3 2-Finger Gripper | Gripper | 2 / 160 | Cylinder grasp | `spring_balls` / `hydroelastic` / `online_sdf` | [spec.json](benchmark_v4/assets/actuators/op3/spec.json) |

M3025 multi-pose Box / T-Block cases:
- `box_top_narrow_center`: Centered top grasp on narrow box face
- `box_oblique25_wide_offcenter`: 25° oblique off-center grasp on wide box face
- `tblock_upright_head_0deg`: Upright T-block centered head grasp (0°)
- `tblock_side_stem_tilt22`: Side-lying T-block oblique stem grasp (-22°)

### Standalone Fingertips (3)

| ID | Name | Channels | Action | Methods | Asset Manifest |
| --- | --- | --- | --- | --- | --- |
| `universa80` | Universa80 Pad | 80 | Diagonal slide reversal | `online_sdf` (`spring_balls`/`hydroelastic` in [USAGE.md](USAGE.md)) | [spec.json](benchmark_v4/assets/actuators/universa80/spec.json) |
| `digit` | DIGIT Pad | 300 | Diagonal slide reversal | `spring_balls` / `hydroelastic` / `online_sdf` | [spec.json](benchmark_v4/assets/actuators/digit/spec.json) |
| `dp_s2015` | DP-S2015 Pad | 52 | Diagonal slide reversal | `spring_balls` / `hydroelastic` / `online_sdf` | [spec.json](benchmark_v4/assets/actuators/dp_s2015/spec.json) |

## Local Assets & Verification

The public repository omits third-party or proprietary CAD/MJCF/USD geometry files. Place locally licensed assets under `benchmark_v4/assets/actuators/<name>/` (`universa80` defaults to `benchmark_v4/assets/universa/`), or specify a custom root via `TACFORGE_ACTUATOR_ASSETS_DIR` / `--assets-dir`.

List registered entries and verify SHA-256 digests:

```bash
python -m benchmark_v4.actuators list
python -m benchmark_v4.actuators doctor
python -m benchmark_v4.actuators doctor --assets-dir /path/to/local_actuator_assets
```

An actuator is ready to run once every entry in `required_files` reports `verified` and `ready: true`.

## CLI Usage

Run simulations inside a Python environment with Isaac Sim 6.0.1, Newton 1.2.1, Warp 1.13.0, and matching MuJoCo/MJWarp (see [USAGE.md](USAGE.md)). Output directories must be new or empty.

```bash
# 1. Standard actuator grasp / hold (m3025 / xhand1 / leap_uskin / tesollo_dex01 / o10 / op3)
python -m benchmark_v4.actuators run --actuator m3025 --method online_sdf --output benchmark_v4/outputs/m3025_online_sdf
python -m benchmark_v4.actuators run --actuator m3025 --method spring_balls --output benchmark_v4/outputs/m3025_spring
python -m benchmark_v4.actuators run --actuator m3025 --method hydroelastic --output benchmark_v4/outputs/m3025_hydro

# 2. M3025 multi-pose Box / T-Block (4 poses x 3 methods)
python -m benchmark_v4.actuators multipose --case box_oblique25_wide_offcenter --method online_sdf --output benchmark_v4/outputs/m3025_box25_sdf
python -m benchmark_v4.actuators multipose --case tblock_side_stem_tilt22 --method hydroelastic --output benchmark_v4/outputs/m3025_tblock22_hydro
python -m benchmark_v4.actuators multipose --case all --method spring_balls --output benchmark_v4/outputs/m3025_all_spring

# 3. Standalone fingertip press-slide reversal (digit / dp_s2015 / universa80)
python -m benchmark_v4.actuators tip --sensor digit --method online_sdf --output benchmark_v4/outputs/digit_online_sdf
python -m benchmark_v4.actuators tip --sensor dp_s2015 --method spring_balls --output benchmark_v4/outputs/dp_s2015_spring
python -m benchmark_v4.actuators tip --sensor universa80 --method online_sdf --output benchmark_v4/outputs/universa80_online_sdf
```

Pass `--steps N` (`0` = full trajectory) to `run`, `multipose`, or `tip` for fast smoke verification; `run --method online_sdf` also supports `--max-windows W`. Smoke runs explicitly record `run_mode: "smoke"`, `smoke_limited: true`, `full_physical_acceptance: false`, and `passed: false` alongside structural `smoke_checks`.

## Output Format

Each run writes to the output directory:

- `signals.npz`: 200 Hz `time_s`, per-pad local 3-axis force arrays (`force_uvn_N` or pad-named arrays), object poses, and joint states.
- `source.json`: Method metadata, backend, physics parameters, force summary metrics, and `physical_calibration: false` (plus `tactile_mode: "online_inprocess_sdf"`, `parent_method: null`, `coupling_mode: "online_one_way_readout"` for `online_sdf`).
- `rigid_contacts.npz` (`online_sdf` only): Raw rigid-body contact event audit log.
