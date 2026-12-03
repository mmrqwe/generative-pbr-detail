# 示例 · 富尔达地区的战后临街住宅

这是一栋原创三层商住街屋。屋顶长檐朝街，立面是浅色抹灰，底部用当地街景常见的砂岩勒脚。一层有朴素橱窗，上面两层是住宅。设计借鉴市政手册所述的富尔达市中心小尺度街屋，以及当地战后零售空间的历史背景。示例呈现一种地区建筑语汇。[市政街景手册，第 14 页](https://www.fulda.de/d67/61_Stadtplanungsamt/Stadtplanung/Moeblierungshandbuch_und_Beleuchtungskonzept/Fulda_Moeblierungshandbuch_Beleuchtungskonzept1_digital_web.pdf#page=14) · [市博物馆战后史资料](https://www.fulda.de/d67/41_Kulturamt/Vonderau_Museum/Sonderausstellungen/Als_die_Demokratie_zurueckkam_-_75_Jahre_Verfassung_in_Hessen_und_Fulda/Broschuere_Stelen_Orte_Demokratie_WEB.pdf#page=10)

![富尔达风格街屋材质增强、贴图重建与换光](../docs/fulda-overview.png)

## 复现

```powershell
.venv/Scripts/python.exe examples/fulda_house.py inputs/fulda-house
Invoke-WebRequest 'https://dl.polyhaven.org/file/ph-assets/HDRIs/exr/1k/studio_small_09_1k.exr' -OutFile 'inputs/studio_small_09_1k.exr'
$mesh = 'inputs/fulda-house/house.obj'
$scene = @('--albedo','inputs/fulda-house/color.png',
           '--roughness','inputs/fulda-house/roughness.png',
           '--metallic','inputs/fulda-house/metallic.png',
           '--environment','inputs/studio_small_09_1k.exr',
           '--size','384','--texture-size','1024','--render-spp','448')
$edit = 'Weather an ordinary postwar shop house from the Fulda region, with warm pale plaster, reddish sandstone and dark clay roof tiles.'

.venv/Scripts/python.exe detail.py run $mesh @scene --prompt $edit --out results/fulda-request
```

用 ImageGen 编辑条件图，并保留所有视角、原始结构和灯光。本次目标给红棕色瓦面加入细密分缝与逐瓦色差，在砂岩勒脚和窗台下方加入少量潮痕。将编辑结果保存到 `inputs/fulda-house/imagegen-grid.png`。

```powershell
.venv/Scripts/python.exe detail.py run $mesh @scene --prompt $edit --fit-spp 128 --fit-steps 540 --target-grid inputs/fulda-house/imagegen-grid.png --out results/fulda-house
.venv/Scripts/python.exe examples/material_comparison.py results/fulda-house --views 1 6 --closeup 102 69 120 --title 'A street house in the Fulda region'
```

实测使用九张 384×384 视图、1024×1024 贴图和 128 spp 反求采样。瓦面的整体层次、勒脚和窗下潮痕在换光后仍可见，最细的横纵瓦缝在重建中有所柔化。导出的 GLB 通过 Khronos 格式校验。

原始模型由本项目生成。对照图包含 ImageGen 编辑目标和 Mitsuba 渲染的 PBR 重建。外部参考为市政资料链接，棚拍光使用 Poly Haven 的 CC0 Studio Small 09。[光照资源](https://polyhaven.com/a/studio_small_09)
