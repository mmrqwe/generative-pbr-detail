# 示例 · 磨损珐琅接线盒

示例用一个原创圆角接线盒，带独立 UV 图集、金属螺丝和铭牌。基础材质为干净的蓝绿色珐琅。ImageGen 增加局部掉漆、细小锈点和边缘点蚀。对照图展示的重建和换光来自导出的 PBR 贴图。[示例对照](../docs/enamel-overview.png)

## 复现

```powershell
.venv/Scripts/python.exe examples/enamel_box.py results/enamel-source
New-Item -ItemType Directory -Path inputs -Force | Out-Null
Invoke-WebRequest 'https://dl.polyhaven.org/file/ph-assets/HDRIs/exr/1k/studio_small_09_1k.exr' -OutFile 'inputs/studio_small_09_1k.exr'
$asset = 'results/enamel-source/enclosure.obj'
$scene = @('--albedo','results/enamel-source/clean_color.png',
           '--roughness','results/enamel-source/clean_roughness.png',
           '--metallic','results/enamel-source/metallic.png',
           '--environment','inputs/studio_small_09_1k.exr')
$edit = 'Localized enamel chips, fine pitting and traces of rust on a teal electrical enclosure'

.venv/Scripts/python.exe detail.py run $asset @scene --prompt $edit --seed 73 --out results/enamel-request
```

用 ImageGen 编辑 `results/enamel-request/input_grid.png`。示例在提示中强调螺丝左上角、盒盖外沿及盒身下缘的局部磨损，并要求在其他可见视角重复同一位置。可附一张已获得使用权的材质参考，说明该图只约束珐琅的颜色和磨损。生成图保存到 `inputs/edited_grid.png`。

> Paint realistic localized fine damage to the teal enamel only. Add near-navy pitting, weathered petrol-blue pigment, finely broken edges and tiny warm orange rust flecks around the lid corners and along the lowest edges. Keep the center quiet. Repeat a thin chip beside the front top-left screw, small pits at the bottom-right edge and light oxidation near the rear upper-right corner whenever each location is visible. Preserve the exact nine views, all hardware and lighting.

```powershell
.venv/Scripts/python.exe detail.py run $asset @scene --prompt $edit --seed 73 --fit-steps 560 --target-grid inputs/edited_grid.png --out results/enamel-imagegen
.venv/Scripts/python.exe examples/material_comparison.py results/enamel-imagegen --views 0 8 --closeup 63 60 69 --title 'Weathered enamel enclosure'
```

已验证的一次运行使用九张 320×320 视图、512×512 贴图、128 spp 前后向反求采样，以及 560 次迭代。九张轮廓 IoU 均处在约 0.976–0.992。相对图像损失由 0.00424 降至 0.00046。发布图的重建和换光使用导出的贴图，并以 768 spp 重渲染预览。生成结果可能因 ImageGen 服务输出变化而不同。

棚拍光来自 Poly Haven 的 Studio Small 09，作者为 Sergej Majboroda，许可为 CC0 1.0。[光照资源](https://polyhaven.com/a/studio_small_09)
