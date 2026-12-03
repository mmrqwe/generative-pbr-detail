# 研究来源与第三方许可

项目代码是对 Saeed Hadadan 等人发表的《Generative Detail Enhancement for Physically Based Materials》的独立实现。论文及其项目页的署名见 [CITATION.cff](CITATION.cff)。仓库的 [MIT 许可](LICENSE) 适用于本项目的源代码和相应文档。论文、原作者的代码及其示例资源由各自的权利人授权。 [论文](https://doi.org/10.1145/3721238.3730751) · [原项目页](https://generative-detail.github.io/) · [作者仓库](https://github.com/saeedhd96/generative-detail)

## 运行依赖

以下依赖通过包管理器单独安装。各依赖的许可证及其随包提供的第三方声明分别适用。

| 依赖 | 上游许可 |
| --- | --- |
| PyTorch | [BSD-3-Clause](https://github.com/pytorch/pytorch/blob/v2.8.0/LICENSE) |
| Diffusers、Transformers、Accelerate | Apache-2.0。 [Diffusers](https://github.com/huggingface/diffusers/blob/v0.35.2/LICENSE) · [Transformers](https://github.com/huggingface/transformers/blob/v4.55.4/LICENSE) · [Accelerate](https://github.com/huggingface/accelerate/blob/v1.10.1/LICENSE) |
| Mitsuba 3、Dr.Jit | BSD-3-Clause。 [Mitsuba 3](https://github.com/mitsuba-renderer/mitsuba3/blob/v3.7.1/LICENSE) · [Dr.Jit](https://github.com/mitsuba-renderer/drjit/blob/v1.2.0/LICENSE) |
| NumPy | [BSD-3-Clause](https://github.com/numpy/numpy/blob/v2.2.6/LICENSE.txt) |
| Numba | [BSD-2-Clause](https://github.com/numba/numba/blob/0.62.1/LICENSE) |
| Pillow | [MIT-CMU](https://github.com/python-pillow/Pillow/blob/11.3.0/LICENSE) |

## 模型和示例资源

- 模型权重由运行环境从 Hugging Face 获取。各模型卡及上游许可适用于相应权重。Stable Diffusion 1.5 使用 CreativeML Open RAIL-M，Tile 和 NormalBAE ControlNet 的模型卡标为 OpenRAIL。 [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) · [Tile](https://huggingface.co/ControlNet-1-1-preview/control_v11f1e_sd15_tile) · [NormalBAE](https://huggingface.co/lllyasviel/control_v11p_sd15_normalbae)
- 棚拍环境示例使用 Sergej Majboroda 为 Poly Haven 创作的 Studio Small 09 HDRI，许可为 CC0 1.0。 [资源页](https://polyhaven.com/a/studio_small_09) · [Poly Haven 许可](https://polyhaven.com/license)
- 接线盒网格由本项目创建。公开对照图包含 ImageGen 对接线盒视图的编辑、以及本项目从导出贴图得到的重建和换光。OpenAI 生成内容适用相应服务条款以及输入素材的权利。 [OpenAI 使用条款](https://openai.com/policies/terms-of-use/)
- 富尔达风格街屋的网格由本项目创建。市政资料用于核对地区街屋特征与战后背景，公开图使用本项目的渲染和 ImageGen 编辑。 [设计参考与复现](examples/fulda.md)
