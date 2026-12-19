# 柔性物体接触 · V4.2

[English](README.md) · [传感器演示](https://drgon-li.github.io/TacForge/zh.html#deformable) · [逐条检查](samples/checks.json) · [复现参数](protocols.json)

## 读取三维力

在仓库根目录使用 Python 3.12 和 NumPy。读取[18 条样例](samples)无需 CUDA、仿真器或传感器 CAD。

```bash
python -m benchmark_v4.deformable.samples
```

```python
from benchmark_v4.deformable.samples import read

data = read("duck", "fem")
f = data["force_uvn_N"]                     # (440, 2, 80, 3)
compression = -f[:, 0, :, 2].sum(axis=1)   # 第一指感测区压缩合力，单位 N
print(data["time_s"][198], compression[198])
```

| 场景 | 物体与动作 | 200 Hz 记录 |
| --- | --- | --- |
| `sponge` | 24 × 24 × 32 mm 圆角海绵，双指抓放 | 440 帧，双指 |
| `duck` | 带密闭内腔的空心橡皮鸭，双指抓放 | 440 帧，双指 |
| `press` | 18 × 20 × 20 mm 海绵底面固定，分级压入、往返拖动、扭转、斜压和重复正压 | 500 帧，单指 |

每帧记录截至 `time_s` 的前 5 ms 内指垫所受平均力，单位 N。u 和 v 为局部切向轴，n 指向胶面外侧，受压时 Fn 为负。`taxel_uv_m` 保存 80 个触元的局部坐标，单位 m。阵列外载荷存于 `rim_uvn_N`。对于弹性核，它表示感测区输入传至背板外围的力。只有弹性核提供估计表面位移 `displacement_uvn_m`。网页上的指垫演示各自使用独立色标。[执行器曲线](../../ACTUATORS.zh-CN.md)使用另一组抓放记录。

## 重跑仿真

使用[运行指南](../../USAGE.zh-CN.md)中的 CUDA 环境和仓库依赖，安装 Open3D 0.19.0 用于预处理。代码调用 Newton 1.2.1 半隐式求解器内部接口和 Warp 1.13.0，无需启动 Isaac Sim 图形界面。先按[资产说明](../../THIRD_PARTY_NOTICES.md)在本地提供指定的 `benchmark_v4/assets/universa/silicone.stl`。

```bash
python -m benchmark_v4.deformable duck all out/duck --dry-run
python -m benchmark_v4.deformable.prepare
python -m benchmark_v4.deformable.pad_check --device cpu
python -m benchmark_v4.deformable sponge elastic out/sponge
python -m benchmark_v4.deformable duck fem out/duck
python -m benchmark_v4.deformable press all out/press
```

首行只列出命令。预处理会在 `benchmark_v4/outputs/deformable/pad` 下生成硅胶距离场、压力柱高度和胶垫体网格。每次使用新的输出目录。每种方法生成 `raw.npz`、`run.json` 和 `audit.json`。执行时保留 Python 断言，结束后查看各项检查结果。`all` 会运行五条动力学轨迹并生成一条弹性核读出。

| 方法参数 | 接触与读出 |
| --- | --- |
| `box` | 80 块刚性顶面按胶面取高并积分三维力，忽略侧壁。 |
| `spring` | 每个轴向滑块有四个半径 0.625 mm 的球冠，弹簧刚度 25 kN/m，被动限位单独记载。 |
| `sdf` | 插值查询 75 µm 硅胶距离场，侵入量和切向接触历史产生作用于物体的力。 |
| `hydro` | 自定义压力柱模型按投影面积积分压力和粘滑摩擦，胶边使用 CAD 距离场。 |
| `fem` | 同时推进四面体指垫和物体，按材料接触面积分配载荷。随动指垫未计入基座加速度项。 |
| `elastic` | 从 SDF 子格载荷计算底部固定线弹性层的背板反力，E = 1 MPa，ν = 0.45。结果存于 `sdf_elastic`，复用同目录下 `sdf` 的运动轨迹。 |

五种动力学方案使用自定义 Warp 接触积分。双指取放只规定基座位姿，物体受重力、手指接触和桌面支撑自由运动。海绵采用均匀材料。鸭子的小球方法下降 34 mm，其余下降 26.5 mm，放回阶段不适合直接按同轨迹排名。未验证机器人关节反馈和实物标定。

## 渲染新轨迹

另需本地提供指定的 `housing.stl`，安装 Numba、OpenCV、Matplotlib、Pillow 和支持 libx264 的 FFmpeg。使用新的输出目录。加 `--preview` 可只生成一帧。回放使用物体实际表面节点与指垫参考几何，以 60 fps 播放 200 Hz 记录。随附的精简数组只用于查看信号，不含渲染所需的完整几何轨迹。

```bash
python -m benchmark_v4.deformable.render out/duck/fem out/duck-video
```

## 如何解读结果

12 条双指取放和 6 条单指按压记录均通过动作与力平衡检查。弹性核的动作和动力学平衡沿用 SDF，另检验载荷守恒。双指离桌期间均未失载，0.90–1.42 s 悬停和横移窗口内未检测到触元反向跳变候选。

严格全程信号筛查通过 **海绵取放 4/6、橡皮鸭取放 0/6、海绵按压 4/6**。筛查综合考虑保持波动、失载、卸载残余、力平衡、触元和整指的反向跳变。当相邻两个力增量的点积为负，且两者幅值均超过 0.1 mN 加该通道峰值的 5% 时，保留候选帧。接触切换也可能触发标记，需要结合时刻复核。每组只有一条代表记录，不能推断随机抓取成功率。详见[检查代码](audit.py)和[事件时刻](samples/checks.json)。
