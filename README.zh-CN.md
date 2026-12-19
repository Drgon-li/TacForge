# TacForge · V4.2

[English](README.md) · **简体中文**　｜　[交互演示](https://drgon-li.github.io/TacForge/zh.html) · [论文](https://arxiv.org/abs/2612.16464) · [运行指南](USAGE.zh-CN.md) · [执行器](ACTUATORS.zh-CN.md)

TacForge 在 Isaac Sim 与 Newton 环境中模拟触觉和接近觉。V4.2 面向柔性物体，记录每个触元的两个切向力和一个法向力。用海绵观察大面积压缩，用空心橡皮鸭观察曲面接触与抓放过程中的载荷转移。

## 七种触觉仿真方法

| 海绵 · 连续 FEM | 空心橡皮鸭 · 水弹性 |
| :---: | :---: |
| [![海绵接触](media/deformable-sponge.jpg)](media/deformable-sponge.mp4) | [![空心鸭接触](media/deformable-duck.jpg)](media/deformable-duck.mp4) |

Universa80 的 80 个触元各输出两个切向分量和一个法向分量。观察同一次滑动反向时，可以先看哪些触元仍在受压，再看切向箭头何时转向。

| 方法 | 三维力如何得到 | 建议观察 |
| --- | --- | --- |
| 刚性多 BOX | 将接触面分成 80 块，分别积分各块顶面上的接触力。 | 接触斑经过相邻触元边界时，载荷如何转移。 |
| 弹簧小球 | 每个弹簧滑块支撑四个球冠，汇总球冠上的接触反力。 | 细小凸起经过球冠和间隙时，哪些触元开始承载。 |
| 连续 FEM | 用四面体网格求解胶垫形变，按材料表面的接触面积分配载荷。柔性场景同时求解物体形变。 | 胶垫与物体相互挤压时，接触区如何铺开。 |
| 水弹性 | 在接触斑内积分分布压力和黏滑摩擦力。柔性场景使用压力柱模型。 | 曲面压入与旋转时，压力分布和剪切方向如何变化。 |
| SDF 接触斑 | 由有符号距离估计局部压入量，结合切向接触历史计算摩擦力。 | 从静止到滑动，再到反向时的局部剪切。 |
| 有限厚度弹性核 | 把 SDF 载荷施加到胶层响应模型上，估计固定背板上的反力。 | 同一接触载荷如何扩散到相邻触元。 |
| 物体中心 | 从物体受到的接触力和作用点重建指垫反力，再通过胶层估计各触元的三维力。 | 物体受力与指垫载荷的对应关系，以及感测区和外壳各自承担的力。 |

[对比仿真方法](https://drgon-li.github.io/TacForge/zh.html#methods) · [物体中心单指演示](https://drgon-li.github.io/TacForge/zh.html?deformable=object#deformable) · [复现与信号检查](benchmark_v4/deformable/README.zh-CN.md)

柔性接触示例中，前五种方法分别推进动力学。弹性核复用 SDF 轨迹。物体中心在执行器示例中读取 SDF 接触记录，默认胶层横向刚度为 1×。后两种方法的触元力均为估计值。各段视频独立设定色标，定量对比请使用相同工况下以 N 为单位的数组。

在[首页交互演示](https://drgon-li.github.io/TacForge/zh.html#results)中选择 **物体中心**，点选海绵下方的触元，即可跟踪滑动反向时的三维力。这段记录没有接近距离，左图显示切向力大小。

**如何解读样例**　[18 条柔性接触记录](benchmark_v4/deformable/samples/checks.json)均通过动作与力平衡检查。按全程读数稳定性标准，海绵按压和海绵抓放各有 4/6 条通过，空心鸭抓放为 0/6。用于训练前，请检查接触建立与释放阶段的[逐条结果和判据](benchmark_v4/deformable/README.zh-CN.md#如何解读结果)。

## 从物体受力看抓放

| OP3 · 海绵 · 弹簧小球 | XHAND1 · 空心橡皮鸭 · 水弹性 |
| :---: | :---: |
| [![海绵抓放](media/op3-sponge-spring.jpg)](media/op3-sponge-spring.mp4) | [![空心鸭抓放](media/xhand1-duck-hydro.jpg)](media/xhand1-duck-hydro.mp4) |

在[执行器对照](https://drgon-li.github.io/TacForge/zh.html#actuator-compare)中切换方法，点击视频放大，暂停查看提起物体时的三维力。

[48 组记录](benchmark_v4/interaction/samples)覆盖 OP3、M3025、XHAND1、O10、LEAP + uSkin 和 Tesollo DG-5F + DEX-01。六款执行器分别使用弹簧小球、水弹性和 SDF 抓放两种物体，共 36 组接触仿真。手指按给定轨迹运动，物体自由响应。

选择 **物体中心** 可查看六款执行器抓放海绵和空心橡皮鸭的 12 组读出。它们复用 SDF 接触动力学，分别记录感测区和外围壳体承担的载荷。

## 离线读取

在仓库根目录使用 Python 3.12，无需 CUDA 或厂商 CAD。

```bash
python -m pip install -r requirements.txt
python -m benchmark_v4.run list
python -m benchmark_v4.interaction verify
python -m benchmark_v4.deformable.samples
```

```python
from benchmark_v4.interaction import read

trial = read("xhand1", "duck", "object")
force = trial["force_uvn_N"]        # (440, 240, 3)，局部 U、V、N
support = trial["object_world_N"][:, 2]  # 手对物体的竖直合力，单位 N
```

每个样本为前 5 ms 的平均力，采样率 200 Hz。触元法向朝外，受压通常为负。不同触元的局部坐标可能不同。仿真量未经实物标定，动作检查与信号跳变检查分别报告。

[Apache-2.0](LICENSE) 适用于 TacForge 自有代码与原创示例。外部资产与许可见[第三方说明](THIRD_PARTY_NOTICES.md)。
