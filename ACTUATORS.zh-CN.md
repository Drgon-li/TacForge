# 柔性物体抓放 · 执行器三维力

[English](ACTUATORS.md) · [项目主页](README.zh-CN.md) · [样例索引](benchmark_v4/interaction/samples/index.json)

## 先看一条记录

在仓库根目录安装 [Python 依赖](requirements.txt) 后，运行以下命令。读取记录无需厂商资产和 GPU。

```bash
python -m benchmark_v4.interaction verify
python -m unittest benchmark_v4.interaction.test_readout
```

```python
from benchmark_v4.interaction import read

a = read("op3", "sponge", "spring")
force = a["force_uvn_N"]                    # 440 × 160 × 3
hand = a["object_world_N"]                  # 440 × 3
print(a["time_s"][199], hand[199, 2])       # 1.00 s，竖直承托力 N
```

| 参数 | 执行器 | 夹持面触元数 | 本地资产子目录 |
| --- | --- | ---: | --- |
| `op3` | OmniPicker3 | 160 | `op3/vendor/op3_flex121/assets` |
| `m3025` | M3025 | 154 | `m3025` |
| `xhand1` | XHAND1 | 240 | `xhand1` |
| `o10` | O10 | 34 | `o10/omnihand_isaacsim/assets` |
| `leap` | LEAP + uSkin | 60 | `leap_uskin` |
| `tesollo` | Tesollo DG-5F + DEX-01 | 1480 | `tesollo_dex01` |

各取两侧夹持面的通道，数量随布局变化。物体为 `sponge` 或 `duck`。方法为 `spring`、`hydro`、`sdf` 或 `object`。前三种分别使用弹簧小球、压力柱、距离场接触。最后一项为物体中心，复用 SDF 接触动力学。

## 读取三维力

- `time_s` 给出 5 ms 窗口末时刻，范围 0.005–2.200 s。每帧保存窗口平均力。网页以 mN 显示，视频半速，每张画面对应四个采样窗口的最后一帧。触元曲线固定选取 0.90–1.42 s 内平均力幅值最大的一个通道。
- `force_uvn_N` 是物体对触元的局部三维力，单位 N。U、V 沿表面，N 朝外，受压通常为负。`pad_index` 标识指垫，`global_ids` 保留设备通道编号。不同触元的向量要转到同一坐标系后再求和。
- `object_world_N` 是手对物体的世界坐标合力，Z 朝上，不含重力和桌面支持力。基础方法从指垫世界反力取反得到，`rim_uvn_N` 另存边缘载荷。物体中心直接累积施加在物体上的力，区分感测区和边缘、壳体。运动时应在各子步变换力。

## 物体中心

启用 SDF 接触记录后，可以在同一次仿真中同时得到两种读出。

```python
import numpy as np
from benchmark_v4.interaction import read

a = read("op3", "sponge", "object")
active = a["active_object_net_world_N"]
rim = a["rim_object_net_world_N"]
np.testing.assert_allclose(active + rim, a["object_world_N"], atol=1e-10, rtol=0)
```

- 物体中心按感测区接触位置将反力分配到最多四个同一连通区域的相邻触元，再沿胶层传播。优先使用 CAD 表面相邻关系，OP3 和 O10 使用布局邻接。默认横向刚度 1×，厚度 1.5 mm，泊松比 0.45。权重按列归一，保留合力。局部载荷属于模型估计。
- `object_moment_com_Nm` 是接触力对窗末物体质心的力矩。`unresolved_hand_moment_pad_Nm` 保留感测区反力从实际作用点移至触元中心后未表达的局部力矩。两者单位 N·m。详见[载荷重建](benchmark_v4/interaction/object_side.py)与[胶层模型](benchmark_v4/interaction/topology.py)。

## 检查结果和边界

48 条记录对应 36 组基础动力学案例和 12 组物体中心读出。基础案例通过抬升、放回和动量平衡检查。悬空段 0.90–1.42 s 未标记反向跳变候选，接触和释放阶段仍有候选。索引中的 `air_events` 对基础方法统计悬空期触元与指垫事件，对物体中心统计重建触元事件。`array_events` 为全程触元事件数。`hold_error_pct` 表示基础轨迹在 0.92–0.98 s 和 1.34–1.42 s 的平均竖直承托力相对自重的偏差，最大为 0.734%。

每种组合提供一次示例。执行器按规定的运动学轨迹驱动，物体由 Newton 和 Warp 接触模型推进。没有验证关节受力反馈、随机抓取成功率或真实传感器精度。离线 `verify` 检查文件与读数一致性。完整的动力学复算需要下方的环境和资产。

**同次运行与跨次对照**　12 组物体中心记录中，同次运行每垫作用力与反作用力之和的最大模长为 0.72 µN。普通 SDF 与启用接触记录的 SDF 使用同一接触模型，来自分别存档的运行。两组物体合力的最大分量差为 2.66 mN，出现在 OP3 抓鸭子的 0.875 s。做逐帧对照时，请使用一次 `object` 运行生成的 `raw.npz` 和 `object.npz`。

## 使用本地资产重跑

使用 [运行指南](USAGE.zh-CN.md) 中的 Newton 1.2.1、Warp 1.13.0 与 CUDA 环境。部分模型解析需要 MuJoCo、Open3D 或 trimesh。先准备对应设备的描述、网格、阵列布局和运动学文件。OP3 需要 URDF、OBJ 及 `linkage_kinematics.py`，O10 需要 `hand.usda`、`hand.json` 和 `joint_limits.json`。Tesollo 还需预先将配套的 `tesollo_kinematics.npz` 放入缓存目录。仅使用可信的本地资产。原厂文件和这些设备缓存单独提供，参见[第三方说明](THIRD_PARTY_NOTICES.md)。

```bash
export TACTILE_ASSETS=/path/to/actuator-assets
export TACTILE_CACHE=/path/to/local-cache
python -m benchmark_v4.interaction prepare op3
python -m benchmark_v4.interaction run op3 duck spring out/op3-duck
python -m benchmark_v4.interaction run op3 duck object out/op3-duck-object
```

每次使用新目录。基础结果是 `run.json` 和 `raw.npz`。选择 `object` 时在 SDF 运行过程中保留 `contacts.npz`，再单独生成 `object.npz`。精简样例省略子步接触与原始网格。
