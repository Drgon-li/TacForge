# TacForge

[English](README.md) | **简体中文**

TacForge 是基于 Isaac Sim 与 Newton 构建的阵列触觉与接近觉仿真框架，支持单指垫、双指夹爪及多指灵巧手的三维触觉力读出与沿表面外法向的接近觉仿真。

[在线交互网站](https://drgon-li.github.io/TacForge/zh.html) · [论文（arXiv）](https://arxiv.org/abs/2612.16464) · [使用与复现](USAGE.zh-CN.md) · [执行器模块](ACTUATORS.zh-CN.md) · [第三方说明](THIRD_PARTY_NOTICES.md)

<a href="media/single-l.mp4"><img src="media/single-l.gif" width="600" alt="单指垫接近觉与三维接触力仿真预览"></a>

*单指垫滑动与扭转过程中的接近距离与三维接触力同步预览，点击打开完整视频。*

## 仿真方法

| 方法 | 三维力 / 响应来源 |
| --- | --- |
| 刚性多 BOX | 按碰撞体编号归集的原生求解器接触力 |
| 弹簧小球 | 带轴向弹簧自由度的逐球原生接触力 |
| 连续 FEM | 胶层体网格形变与接触面载荷投影 |
| 水弹性 | 在接触面上积分分布载荷并分配至阵列 |
| SDF 接触斑 | 基于几何侵入与切向历史的估计读出（执行器侧支持在线刚体 SDF） |
| 有限厚度弹性核 | 基于有限厚度、底部固定胶层的线性柔度核估计 |

## 柔性物体三维触觉预览

以下展示扫描柔性物体在压入、对角斜移与反向回移过程中的 80 点三维力（`Fu`、`Fv`、`Fn`）与局部接触斑响应（点击缩略图打开视频，完整六种方法对照请访问[在线交互网站](https://drgon-li.github.io/TacForge/zh.html#deformable)）：

| 可颂 · CAD-SDF | 空心橡皮鸭 · 水弹性 | 姜根 · 有限厚度弹性核 |
| :---: | :---: | :---: |
| [<img src="media/deformable-croissant.jpg" width="280" alt="可颂柔性三维触觉接触预览">](media/deformable-croissant.mp4) | [<img src="media/deformable-duck.jpg" width="280" alt="空心橡皮鸭柔性三维触觉接触预览">](media/deformable-duck.mp4) | [<img src="media/deformable-ginger.jpg" width="280" alt="姜根柔性三维触觉接触预览">](media/deformable-ginger.mp4) |
| [三维力视频](media/deformable-croissant.mp4) | [三维力视频](media/deformable-duck.mp4) | [三维力视频](media/deformable-ginger.mp4) |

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
