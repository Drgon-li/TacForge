# TacForge

[English](README.md) | **简体中文**

TacForge 是基于 Isaac Sim 与 Newton 构建的阵列触觉与接近觉仿真框架，支持单指垫、双指夹爪及多指灵巧手的三维触觉力读出与沿表面外法向的接近觉仿真。

[在线交互网站](https://drgon-li.github.io/TacForge/zh.html) · [论文（arXiv）](https://arxiv.org/abs/2612.16464) · [使用与复现](USAGE.zh-CN.md) · [执行器模块](ACTUATORS.zh-CN.md) · [第三方说明](THIRD_PARTY_NOTICES.md)

<a href="media/single-l.mp4"><img src="media/single-l.gif" width="600" alt="单指垫接近觉与三维接触力仿真预览"></a>

*单指垫滑动与扭转过程中的接近距离与三维接触力同步预览，点击打开完整视频。*

## V4.2 · 柔性物体接触

[在线对比六种方法](https://drgon-li.github.io/TacForge/zh.html#deformable) · [运行与复现](benchmark_v4/deformable/README.zh-CN.md) · [下载 200 Hz 样例](benchmark_v4/deformable/samples)

点击下方四段单指视频，查看按压和剪切时的物体变形与 80 点三维力。海绵还展示了原地扭转和倾斜按压。

| 海绵 · 双体 FEM | 可颂 · 独立 SDF |
| :---: | :---: |
| [![海绵 · 双体 FEM](media/deformable-sponge.jpg)](media/deformable-sponge.mp4) | [![可颂 · 独立 SDF](media/deformable-croissant.jpg)](media/deformable-croissant.mp4) |

| 空心橡皮鸭 · 水弹性 | 姜根 · 弹性核 |
| :---: | :---: |
| [![空心橡皮鸭 · 水弹性](media/deformable-duck.jpg)](media/deformable-duck.mp4) | [![姜根 · 弹性核](media/deformable-ginger.jpg)](media/deformable-ginger.mp4) |

四段视频用于效果展示。可复现的 V4.2 场景和随附数据覆盖海绵与空心橡皮鸭。

| 方法 | 柔性物体接触模型 | 阵列读出 |
| --- | --- | --- |
| 刚性多 BOX | 80 块按胶面取高的固定刚性块 | 各块顶面载荷积分 |
| 弹簧小球 | 每个轴向弹簧滑块连接四个球冠 | 每组球冠的接触合力 |
| 双体 FEM | 同时推进胶垫和物体的变形 | 按材料面积分配接触力 |
| 水弹性压力柱 | 按变形面投影计算压力和粘滑摩擦 | 分区积分法向力与切向力 |
| 独立 SDF | 用胶面有符号距离求接触力并作用于物体 | 局部接触反力 |
| 有限厚度弹性核 | 由 SDF 载荷驱动的固定底部线弹性层 | 估计背板分区力和表面位移 |

其中五种方法参与接触动力学，弹性核复用 SDF 轨迹。刚体与执行器的实现见[使用指南](USAGE.zh-CN.md)及[执行器说明](ACTUATORS.zh-CN.md)。

## 执行器预览

TacForge 提供覆盖夹爪、灵巧手与单指垫的模块化执行器接口（详见 [ACTUATORS.zh-CN.md](ACTUATORS.zh-CN.md)）：

- **M3025**（双指夹爪）：[演示视频](media/m3025-spring_balls.mp4)
- **LEAP + uSkin**（灵巧手）：[演示视频](media/leap-hydroelastic.mp4)
- **XHAND1**（五指灵巧手）：[演示视频](media/xhand1-hydroelastic.mp4)

其余支持适配器还包括 **Tesollo DG-5F + DEX-01**、**O10**、**OP3**、**DIGIT** 与 **DP-S2015**（需本地提供对应资产）。

## 快速开始

安装离线读取与校验依赖（Python 3.12）：

```bash
python -m pip install -r requirements.txt
python -m benchmark_v4.run doctor
python -m benchmark_v4.actuators list
python -m benchmark_v4.actuators doctor
```

完整仿真环境配置（Isaac Sim / Newton / Warp / MuJoCo）及本地资产说明请见 [USAGE.zh-CN.md](USAGE.zh-CN.md) 与 [ACTUATORS.zh-CN.md](ACTUATORS.zh-CN.md)。

## 许可

TacForge 自有代码与自有示例内容采用 [Apache License 2.0](LICENSE)。第三方布局来源、随附许可及资产说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
