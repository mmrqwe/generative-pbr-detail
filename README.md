# Generative PBR Detail

## 研究来源与论文作者

本项目基于以下论文独立实现。多视图生成式材质增强方法及其研究贡献归于论文作者。

**Generative Detail Enhancement for Physically Based Materials**

Saeed Hadadan、Benedikt Bitterli、Tizian Zeltner、Jan Novák、Fabrice Rousselle、Jacob Munkberg、Jon Hasselgren、Bartlomiej Wronski、Matthias Zwicker

*ACM SIGGRAPH 2025 Conference Papers*

如果在研究或创作中使用这套方法，请引用原论文。 [论文](https://arxiv.org/abs/2502.13994) · [ACM 出版页](https://doi.org/10.1145/3721238.3730751) · [作者项目页](https://generative-detail.github.io/) · [引用信息](CITATION.cff)

## 本项目

给现有 3D 资产增加磨损、锈蚀、积灰和涂层细节。默认用 **ImageGen** 编辑多视图渲染，再用 **Mitsuba 3 的可微路径追踪**反求基础色、粗糙度和切线空间法线，导出带材质的 GLB。

### 建筑示例 · 富尔达地区的战后街屋

![三层街屋的原始渲染、生成目标、重建和换光](docs/fulda-overview.png)

一栋带橱窗的原创小城街屋，以暖色抹灰、砂岩勒脚和红棕瓦屋顶做材质增强。[设计参考与复现](examples/fulda.md)

### 道具示例 · 磨损珐琅接线盒

![接线盒的原始渲染、ImageGen 目标、PBR 重建和换光对比](docs/enamel-overview.png)

图中的接线盒为本项目制作。九视角均来自同一网格，目标由 ImageGen 编辑，重建和换光图由 Mitsuba 渲染。生成的细节可以通过项目结果里的贴图单独编辑。[示例设置与复现](examples/enamel.md)

## 方法

论文从已有几何、UV 和材质渲染多视图，用扩散模型编辑，再用可微渲染把细节反求到材质。为减少各视图之间的细节漂移，作者将共享噪声从 UV 投影到各视图，并在扩散模型自注意力里提高几何对应点的权重。

本项目在默认 ImageGen 路径中用同一组相机生成条件图，对输出做轮廓和画幅检查，并用几何遮挡、轮廓遮罩和掠射角权重拟合到同一 UV 图集。ImageGen 的内部噪声与注意力由服务管理。显式选择 `--generator local` 时，SD 1.5 路径启用 UV 共享噪声、跨视图自注意力偏置及双 ControlNet。两条路径共用 Mitsuba 3 的 Path Replay Backpropagation 反求，默认前向与反向各采样 128 spp，最多三次光线反弹。

## 安装

以下是 Windows PowerShell 示例，使用 Python 3.11、uv 和可用的 NVIDIA CUDA 驱动。默认渲染器也可以通过支持 LLVM 的 Mitsuba 安装在 CPU 上运行。

```powershell
uv venv --python 3.11
uv pip install --python .venv/Scripts/python.exe torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

## 加工自己的资产

准备三角化的 Y-up OBJ，使用单个不透明材质，以及 0 到 1 范围内无重叠的 UV0。基础色采用 sRGB，粗糙度和金属度采用线性灰度，法线采用 OpenGL 切线空间（+Y）。可以省略贴图以使用基础预设。工作素材放在 `inputs/`，产物放在 `results/`，这两个目录均被 Git 忽略。

### 1. 生成条件图

```powershell
$asset = 'inputs/asset.obj'
$material = @('--albedo','inputs/color.png','--roughness','inputs/roughness.png')
$edit = 'Preserve dark green enamel and add small chips and rust near worn edges'

.venv/Scripts/python.exe detail.py run $asset @material --prompt $edit --out results/request
```

默认生成 3×3 视图拼图和 `imagegen_prompt.txt`。把 `input_grid.png` 作为 ImageGen 的编辑目标，使用生成的提示词。可以加一张有权使用的材质参考，并注明其用途。编辑时保留所有视角的边框位置、摄像机、背景、照明和轮廓。通过 Codex 执行时，直接提供素材和编辑意图，按照 [AGENTS.md](AGENTS.md) 操作即可。

### 2. 反求贴图

保存 ImageGen 输出，例如 `inputs/edited_grid.png`。沿用首步的模型、贴图、视角数、单视图分辨率和照明。

```powershell
.venv/Scripts/python.exe detail.py run $asset @material --prompt $edit --target-grid inputs/edited_grid.png --out results/enhanced
```

程序会将正方形 ImageGen 画布缩放至输入网格尺寸。它逐张检查轮廓，仅在匹配明确改善时修正小幅位移和统一缩放。位移过大或背景无法可靠分割时，检查 `registration.json` 并重新编辑相应视图。轮廓通过后仍要对照同一处表面细节，因为轮廓匹配只能验证外形。

`--environment` 可传入已知的 HDR/EXR。用 `--relight-environment` 指定第二套照明，或由程序旋转环境光。每次运行使用新的输出目录。

### 3. 换光验收与导出

| 输出 | 用途 |
| --- | --- |
| `enhanced.glb` | 带贴图的模型，可导入 Godot、Blender 或其他 glTF 工具 |
| `base_color.png`、`normal.png`、`roughness.png`、`metallic.png` | 独立的 PBR 通道 |
| `comparison.png` | 全部视角的初始、目标、重建和换光 |
| `registration.json`、`report.json` | 配准结果、参数和反求损失 |

在 `Target` 查看要求的细节是否出现。在 `Recovered PBR` 和换光行检查细节位置与形态，尤其是接缝、倒角和高光区域。损失衡量目标图的拟合误差，视觉验收仍需要对照贴图和换光图。

## 显式本地扩散与快速测试

`--generator local` 启用本地 SD 1.5 和两套 ControlNet。需要时会下载固定版本权重，也可通过 `--model`、`--tile-model`、`--normal-model` 指向已有 Diffusers 权重。本地路径与默认 ImageGen 路径可从相同资产各自生成，用同一反求器对照。

```powershell
.venv/Scripts/python.exe detail.py demo --generator local --out results/local
.venv/Scripts/python.exe -m unittest -v
```

`--renderer local` 提供轻量 CPU/GPU 调试着色器。 `--fixture` 使用已知的程序化目标检查反求和导出。项目示例使用 ImageGen 和 Mitsuba。

## 许可与引用

项目源代码与文档采用 MIT 许可。模型、照明与图像生成来源见第三方说明。公开预览使用本项目创建的示例。[LICENSE](LICENSE) · [第三方许可](THIRD_PARTY.md) · [论文引用](CITATION.cff)
