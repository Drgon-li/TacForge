# TacForge 使用说明

[English](USAGE.md) | **简体中文**

返回：[项目主页](README.zh-CN.md) · [执行器模块](ACTUATORS.zh-CN.md) · [第三方说明](THIRD_PARTY_NOTICES.md)

## V4.2 柔性物体与三维触觉

| 目标 | 入口 | 查看内容 |
| --- | --- | --- |
| 对比六种传感器方法 | [Universa80 使用说明](benchmark_v4/deformable/README.zh-CN.md) | 海绵按压、海绵与空心鸭的双指抓放，共 18 条记录 |
| 查看执行器抓放 | [执行器使用说明](ACTUATORS.zh-CN.md) | 六款执行器和两种物体，共 48 条三维力记录 |

七种方法分布在两个入口。`benchmark_v4.deformable` 的 `all` 包含五种动力学方法和有限厚度弹性核。`benchmark_v4.interaction` 支持 `spring`、`hydro`、`sdf`、`object`，其中 `object` 为物体中心，使用同次运行的 SDF 接触记录。`python -m benchmark_v4.run list` 的 `interfaces` 列出了各入口的可用方法。

[物体中心单指演示](https://drgon-li.github.io/TacForge/zh.html?deformable=object#deformable)单独发布在网页上。海绵使用记录的子格载荷，另外三组根据表面运动重建接触力。仓库随附的 18 条指垫记录和 48 条执行器记录均使用海绵或空心鸭。

在仓库根目录执行以下命令即可离线检查全部记录。重新运行物理求解另需安装下文列出的仿真环境，并按对应模块准备本地资产。

```bash
python -m pip install -r requirements.txt
python -m benchmark_v4.run list
python -m benchmark_v4.interaction verify
python -m benchmark_v4.deformable.samples
python -m unittest benchmark_v4.interaction.test_readout
```

## 读取一条记录

```python
from benchmark_v4.interaction import read

trial = read("xhand1", "duck", "hydro")
print(trial["force_uvn_N"].shape)   # (440, 240, 3)
print(trial["time_s"][199], trial["object_world_N"][199])
```

每个样本为前 5 ms 的平均力，单位 N。触元三维力采用局部切向 U、V 和外法向 N。物体合力使用世界坐标。

## 运行仿真

使用 Python 3.12、Isaac Sim 6.0.1 环境、Newton 1.2.1、Warp 1.13.0 和 CUDA。曲面预处理需安装 Open3D 0.19.0。无需打开 Isaac Sim 图形界面。

使用 Universa80 时，将[指定网格](THIRD_PARTY_NOTICES.md)放入 `benchmark_v4/assets/universa/`。求解需提供 `silicone.stl`，渲染另需 `housing.stl`。先核对资产并预览运行参数。

```bash
python -m benchmark_v4.run doctor
python -m benchmark_v4.deformable duck all out/duck --dry-run
```

按[传感器指南](benchmark_v4/deformable/README.zh-CN.md)完成预处理和求解。执行器使用各自的阵列布局和运动学文件，详见[执行器指南](ACTUATORS.zh-CN.md)。每次运行请使用新的输出目录。
