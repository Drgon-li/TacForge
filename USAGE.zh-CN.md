# TacForge 使用说明

[English](USAGE.md) | **简体中文**

返回：[项目主页](README.zh-CN.md) · [执行器模块](ACTUATORS.zh-CN.md) · [第三方说明](THIRD_PARTY_NOTICES.md)

## V4.2 柔性物体

[海绵与空心橡皮鸭](benchmark_v4/deformable/README.zh-CN.md)的样例已在仓库中。运行 `python -m benchmark_v4.deformable.samples` 即可检查全部信号，无需下载旧版附件。以下附件用于 V4.1。

## 使用 Universa80 样例

**只看演示**　将 `TacForge-V4.1-examples.zip` 单独解压，双击 `index.html` 即可观看。播放视频只需要浏览器。

**配合源码使用**　将同版本的 ZIP 放到源码根目录，在该目录执行下列命令。`-n` 会跳过已有的同名文件，保留源码目录中的说明与许可。

```bash
unzip -n TacForge-V4.1-examples.zip
```

**仿真资产**　复现完整仿真与重新渲染需要提供方交付的 `housing.stl` 和 `silicone.stl`。将两者放进 `benchmark_v4/assets/universa/`，执行 `python -m benchmark_v4.run doctor`，当 `cad` 中两项都显示 `verified` 时即可使用。文件指纹和公开参考资产见 [第三方说明](THIRD_PARTY_NOTICES.md)。

每个动作都有法向和切向两段视频。平移反向可观察切向力变号，原地旋转可观察方向相反的局部剪切，双指抓取可查看两侧对 10 g 球的支撑。接近觉页另附距离、命中掩码及球的实际位姿。

六种方法共用 Universa80 原始外壳和不透明硅胶 CAD。单指视图显示压头相对指垫的运动，双指视图显示两块指垫和被抓球的实际位姿。硅胶外观采用参考形状，FEM 的受载变形不在外观上逐帧重建。右侧面板单独显示 80 点触觉读数。相同动作和力分量在各方法间使用相同色标。

三维力视频按 200 Hz 原始记录每四帧取一帧，以 25 fps 半速播放。图中的秒数为仿真时间。可从随包位姿和阵列重新生成一对视频（需要 NumPy、SciPy、Pillow、Matplotlib 和 FFmpeg）：

```bash
python -m benchmark_v4.tools.force_videos spring_balls grasp review_grasp
```

## 读取一个样例

在源码根目录运行以下命令。[requirements.txt](requirements.txt) 列出离线读取、样例校验和视频绘制所用的 Python 依赖，已在 Python 3.12 下验证。安装好依赖后，样例校验可以离线运行。重新编码视频还需系统中可执行的 `ffmpeg`。

```bash
python -m pip install -r requirements.txt
python -m benchmark_v4.v41 check-window examples/rigid/diagonal
python -m benchmark_v4.tools.check_examples
```

```python
from benchmark_v4.v41 import Episode

pad = Episode("examples/elastic/grasp/0")
force = pad.arrays["force_uvn_N"]   # [时间, 80, 3]，传感器受力，单位 N
valid = pad.arrays["valid"]         # 与 force 同形
window = pad[0]["force_uvn_N"]      # [20, 80, 3]
print(pad.metadata["semantics"])     # estimated
```

触元按 10 行、8 列排列，从 0 编号，索引为 `row * 8 + column`。局部基底依次为 u、v、向外的 n，受压时法向分量为负。物理接触位置处的摩擦分解仅在相应来源提供时保存。200 Hz 数组与原始时间戳配对，100 Hz 因果窗口含当前帧，20 帧首末相距 190 ms。双指样例分别读取 `0` 和 `1`，借助各自的 `basis_world` 转到同一坐标系后再求合力。

单垫小球平移和旋转采用 Newton 的 CPU 求解路径，水弹性双指样例的切向阻抗比为 400。FEM 与水弹性单垫使用 252 帧协议，其他单垫使用 730 帧，抓取每指 560 帧。不同协议的相同帧号可能对应不同动作。复杂外形下 FEM 切向力与偏航力矩的完整平衡仍待核验。

## 运行仿真

**Newton** 使用装有 Isaac Sim 6.0.1、Newton 1.2.1、Warp 1.13.0 及其匹配的 MuJoCo/MJWarp 的 Python 环境。Newton 推进力学状态。使用该环境提供的仿真运行时；USD 场景导出使用其 `pxr`，生成球头显示网格时还需 `trimesh`。进入该环境后先检查依赖，再运行压入或切向动作。输出目录须为新目录。

```bash
python -m benchmark_v4.run doctor
python -m benchmark_v4.run capture --method isaac_rigid --head flat
python -m benchmark_v4.tools.friction_demos --method rigid --demo diagonal --output benchmark_v4/outputs/rigid_slide
python -m benchmark_v4.tools.friction_demos --method spring_balls --demo diagonal --device cpu --native-cpu --load-feedback --sensor-profile universa80_v41_k25k_zeta085_tc600us --output benchmark_v4/outputs/spring_slide
```

平头弹簧小球捕获目录的 `capture.json` 给出 `raw` 路径。以下命令在同一动作上重建 SDF 和弹性核三维力。

```bash
RAW=$(python -c 'import json; print(json.load(open("benchmark_v4/outputs/spring_slide/capture.json"))["raw"])')
python -m benchmark_v4.tools.flat_shear sdf "$RAW" benchmark_v4/outputs/sdf_slide
python -m benchmark_v4.tools.flat_shear elastic "$RAW" benchmark_v4/outputs/elastic_slide
```

更多入口可使用 `--help`。连续体切向动作为 `benchmark_v4.tools.continuum_friction`，刚性、小球及水弹性双指夹具为 `benchmark_v4.physics.sdf_grasp_fixture`，FEM 双指夹具为 `benchmark_v4.physics.fem_grasp`。阵列导出入口为 `benchmark_v4.v41`。

**接近觉** 使用 Newton CPU 推进单球，按指垫表面各触元的外法向查询球面。量程 20 mm，未命中保存为 NaN 并置掩码为假。回放视频需要 FFmpeg、Pillow 和 Matplotlib。

```bash
python -m benchmark_v4.tools.proximity_demo benchmark_v4/outputs/proximity
python -m benchmark_v4.tools.proximity_review benchmark_v4/outputs/proximity benchmark_v4/reports/proximity
```

## 执行器与多姿态仿真

运行 `python -m benchmark_v4.actuators list` 查看支持的资产和方法，使用 `doctor` 校验本地资产。执行器抓取、多姿态抓取和指尖滑动分别使用 `run`、`multipose` 和 `tip`，详见[执行器模块](ACTUATORS.zh-CN.md)。

## 许可

TacForge 自有代码和自有示例内容采用 [Apache License 2.0](LICENSE)。第三方布局来源、随附许可及 CAD 资产说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
