# TacForge 执行器仿真模块（Actuators）

[English](ACTUATORS.md) | **简体中文**

本模块将 **弹簧小球（`spring_balls`）**、**水弹性（`hydroelastic`）** 与 **普通刚体 · 在线 SDF（`online_sdf`）** 三种触觉仿真方法封装为独立执行器入口 [`benchmark_v4/actuators/`](benchmark_v4/actuators/__init__.py)，覆盖 6 款整机夹爪/灵巧手与 3 款单指垫。所有仿真均由 Newton 推进物理状态，所有资产路径与说明链接均保持本地相对路径，不含任何外部网络依赖。

返回：[项目主页](README.zh-CN.md) · [通用使用说明](USAGE.zh-CN.md) · [第三方说明](THIRD_PARTY_NOTICES.md)

## 三种仿真方法

| 方法 | 动力学求解器 | 触觉读出语义 | 耦合方式 | 依赖父轨迹 |
| --- | --- | --- | --- | --- |
| `spring_balls` | Newton `SolverMuJoCo` CPU | 原生接触力（200 Hz：XHAND1 / O10 / Tesollo 为 5 ms 窗口冲量平均；M3025 / LEAP / OP3 / 单指垫 / 多姿态为每 5 ms 瞬时样本） | `two_way_dynamic` | 否 |
| `hydroelastic` | Newton `HydroelasticSDF` + `MJWarp` GPU | 原生连续面载荷（200 Hz：M3025 / LEAP / O10 / Tesollo / 多姿态为 5 ms 窗口冲量平均；XHAND1 / OP3 / 单指垫为每 5 ms 瞬时样本） | `two_way_dynamic` | 否 |
| `online_sdf` | Newton `SolverMuJoCo` CPU 普通刚体 | 估计分布力（200 Hz 5 ms 窗口平均；同进程实时查询真实 CAD / 几何 SDF，按逐单元真实表面法向库仑锥分配） | `online_one_way_readout` | **否**（`parent_method: null`） |

**约定与诚实披露**：

- 三种方法统一输出传感器受力（`force_side: on_sensor`），受压时法向分量为负（`compression_sign: negative_F_n`）。
- 当前所有执行器与指垫方法均标记为 `physical_calibration: false`，反映接触位置、方向与相对变化；跨方法绝对幅值对比需额外实机标定。
- `online_sdf` 在普通刚体物理推进过程中同进程实时计算触觉分布，不依赖水弹性或弹簧小球父轨迹，可独立运行于任意实时交互场景。
- `xhand1` 与 `o10` 在机械结构上存在指壳/掌壳共用刚体碰撞面的物理事实，仿真结果按实际传感表面归属保留真实读出，不做隐藏或伪造。

## 支持的执行器与指垫

完整注册表见 [actuator_registry.json](benchmark_v4/configs/actuator_registry.json)。

### 整机执行器（6 款）

| 标识 | 名称 | 类型 | 传感片 / 通道数 | 支持动作 | 方法 | 资产清单 |
| --- | --- | --- | --- | --- | --- | --- |
| `m3025` | M3025 双指夹爪 | 夹爪 | 2 / 154 | 圆柱抓取、4 组方块/T 字块多姿态抓放 | `spring_balls` / `hydroelastic` / `online_sdf` | [spec.json](benchmark_v4/assets/actuators/m3025/spec.json) |
| `xhand1` | XHAND1 五指灵巧手 | 灵巧手 | 5 / 600 | 圆柱抓放 | `spring_balls` / `hydroelastic` / `online_sdf` | [spec.json](benchmark_v4/assets/actuators/xhand1/spec.json) |
| `leap_uskin` | LEAP + uSkin 灵巧手 | 灵巧手 | 18 / 368 | 掌内托持圆柱 | `spring_balls` / `hydroelastic` / `online_sdf` | [spec.json](benchmark_v4/assets/actuators/leap_uskin/spec.json) |
| `tesollo_dex01` | Tesollo DG-5F + DEX-01 | 灵巧手 | 5 / 3700 | 圆柱抓放（需 `pxr`） | `spring_balls` / `hydroelastic` / `online_sdf` | [spec.json](benchmark_v4/assets/actuators/tesollo_dex01/spec.json) |
| `o10` | O10 五指灵巧手 | 灵巧手 | 6 / 167 | 圆柱抓放（需 `pxr`） | `spring_balls` / `hydroelastic` / `online_sdf` | [spec.json](benchmark_v4/assets/actuators/o10/spec.json) |
| `op3` | OP3 双指夹爪 | 夹爪 | 2 / 160 | 圆柱抓放 | `spring_balls` / `hydroelastic` / `online_sdf` | [spec.json](benchmark_v4/assets/actuators/op3/spec.json) |

M3025 多姿态方块/T 字块测试包含 4 个标准工况：

- `box_top_narrow_center`：方块正抓窄面居中
- `box_oblique25_wide_offcenter`：方块 25° 斜抓宽面偏心
- `tblock_upright_head_0deg`：T 字块直立头部 0° 居中
- `tblock_side_stem_tilt22`：T 字块横放柄部 -22° 斜抓

### 单指垫（3 款）

| 标识 | 名称 | 通道数 | 动作 | 方法 | 资产清单 |
| --- | --- | --- | --- | --- | --- |
| `universa80` | Universa80 单指垫 | 80 | 对角滑移反向 | `online_sdf`（`spring_balls`/`hydroelastic` 见 [USAGE.md](USAGE.md)） | [spec.json](benchmark_v4/assets/actuators/universa80/spec.json) |
| `digit` | DIGIT 单指垫 | 300 | 对角滑移反向 | `spring_balls` / `hydroelastic` / `online_sdf` | [spec.json](benchmark_v4/assets/actuators/digit/spec.json) |
| `dp_s2015` | DP-S2015 单指垫 | 52 | 对角滑移反向 | `spring_balls` / `hydroelastic` / `online_sdf` | [spec.json](benchmark_v4/assets/actuators/dp_s2015/spec.json) |

## 本地资产配置与校验

公开源码树不包含第三方或专有 CAD/MJCF/USD 原始资产文件。请将本地授权资产放到默认目录 `benchmark_v4/assets/actuators/<name>/`（`universa80` 默认复用 `benchmark_v4/assets/universa/`），或通过环境变量 `TACFORGE_ACTUATOR_ASSETS_DIR` / `--assets-dir` 指定本地资产根目录。

执行以下命令列出模块清单并校验每个执行器的本地文件 SHA-256 指纹：

```bash
python -m benchmark_v4.actuators list
python -m benchmark_v4.actuators doctor
python -m benchmark_v4.actuators doctor --assets-dir /path/to/local_actuator_assets
```

当对应执行器的所有 `required_files` 均显示 `verified` 且 `ready: true` 时即可运行仿真。

## 命令行入口

运行仿真需在安装好 Isaac Sim 6.0.1、Newton 1.2.1、Warp 1.13.0 及匹配 MuJoCo / MJWarp 的 Python 环境中执行（详见 [USAGE.md](USAGE.md)）。每个输出目录必须为新建或空目录，防止覆盖已有结果。

```bash
# 1. 整机执行器标准抓放（m3025 / xhand1 / leap_uskin / tesollo_dex01 / o10 / op3）
python -m benchmark_v4.actuators run --actuator m3025 --method online_sdf --output benchmark_v4/outputs/m3025_online_sdf
python -m benchmark_v4.actuators run --actuator m3025 --method spring_balls --output benchmark_v4/outputs/m3025_spring
python -m benchmark_v4.actuators run --actuator m3025 --method hydroelastic --output benchmark_v4/outputs/m3025_hydro

# 2. M3025 多姿态方块 / T 字块（4 种姿态 × 3 种方法）
python -m benchmark_v4.actuators multipose --case box_oblique25_wide_offcenter --method online_sdf --output benchmark_v4/outputs/m3025_box25_sdf
python -m benchmark_v4.actuators multipose --case tblock_side_stem_tilt22 --method hydroelastic --output benchmark_v4/outputs/m3025_tblock22_hydro
python -m benchmark_v4.actuators multipose --case all --method spring_balls --output benchmark_v4/outputs/m3025_all_spring

# 3. 单指垫压入与对角滑移反向（digit / dp_s2015 / universa80）
python -m benchmark_v4.actuators tip --sensor digit --method online_sdf --output benchmark_v4/outputs/digit_online_sdf
python -m benchmark_v4.actuators tip --sensor dp_s2015 --method spring_balls --output benchmark_v4/outputs/dp_s2015_spring
python -m benchmark_v4.actuators tip --sensor universa80 --method online_sdf --output benchmark_v4/outputs/universa80_online_sdf
```

`--steps N` 参数可用于 `run`、`multipose` 与 `tip` 任意仿真命令进行快速烟雾验证（`0` 表示完整轨迹）；`run --method online_sdf` 还支持按 5 ms 采样窗口截断的 `--max-windows W`。短步烟雾运行（如 `--steps 10`）会写出真实部分窗口与实际仿真时长（`simulated_s`、`window_substeps`），并在 `source.json` 中显式区分烟雾自检与完整物理验收：`run_mode: "smoke"`、`smoke_limited: true`、`full_physical_acceptance: false`、`passed: false`，仅对数值有限性与力守恒等结构性指标给出 `smoke_checks` / `smoke_passed`。OP3 的原生 `spring_balls` / `hydroelastic` 运行会在 `output/raw/` 保留底层原生记录（支持只读资产目录与任意用户输出目录），并在 `output/` 按每 5 ms 抽取一次原生力样本导出标准化双指 160 通道 `signals.npz` 与 `source.json`。

## 输出格式

每次运行在目标目录生成：

- `signals.npz`：200 Hz 采样时间戳 `time_s`、各传感片局部三维力 `force_uvn_N`（或按传感片命名的局部力数组）、物体位姿与关节状态。
- `source.json`：方法标识、求解器后端、物理参数、力学汇总指标与 `physical_calibration: false` 声明；`online_sdf` 同时记录 `tactile_mode: "online_inprocess_sdf"`、`parent_method: null` 与 `coupling_mode: "online_one_way_readout"`。
- `rigid_contacts.npz`（`online_sdf` 附加）：普通刚体求解器原始接触事件审计记录。
