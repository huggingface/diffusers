<!---
Copyright 2022 - The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

<p align="center">
    <br>
    <img src="https://raw.githubusercontent.com/huggingface/diffusers/main/docs/source/en/imgs/diffusers_library.jpg" width="400"/>
    <br>
<p>
<p align="center">
    <a href="https://github.com/huggingface/diffusers/blob/main/LICENSE"><img alt="GitHub" src="https://img.shields.io/github/license/huggingface/datasets.svg?color=blue"></a>
    <a href="https://github.com/huggingface/diffusers/releases"><img alt="GitHub release" src="https://img.shields.io/github/release/huggingface/diffusers.svg"></a>
    <a href="https://pepy.tech/project/diffusers"><img alt="GitHub release" src="https://static.pepy.tech/badge/diffusers/month"></a>
    <a href="CODE_OF_CONDUCT.md"><img alt="Contributor Covenant" src="https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg"></a>
    <a href="https://twitter.com/diffuserslib"><img alt="X account" src="https://img.shields.io/twitter/url/https/twitter.com/diffuserslib.svg?style=social&label=Follow%20%40diffuserslib"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>

🤗 Diffusers 是用于图像、音频乃至分子 3D 结构生成的前沿预训练扩散模型首选库。无论需要极简的推理方案，还是从零训练自有扩散模型，🤗 Diffusers 都是兼顾两者的模块化工具箱。本库的设计理念注重[易用性优于极致性能](https://huggingface.co/docs/diffusers/conceptual/philosophy#usability-over-performance)、[简单胜于容易](https://huggingface.co/docs/diffusers/conceptual/philosophy#simple-over-easy)以及[可定制性优于过度抽象](https://huggingface.co/docs/diffusers/conceptual/philosophy#tweakable-contributor-friendly-over-abstraction)。

🤗 Diffusers 提供三大核心组件：

- 只需数行代码即可运行推理的前沿[扩散管线（diffusion pipelines）](https://huggingface.co/docs/diffusers/api/pipelines/overview)。
- 可互换的噪声[调度器（schedulers）](https://huggingface.co/docs/diffusers/api/schedulers/overview)，用于权衡不同的扩散速度与输出质量。
- 可作为构建块使用的预训练[模型（models）](https://huggingface.co/docs/diffusers/api/models/overview)，与调度器组合即可构建端到端扩散系统。

## 安装

建议在虚拟环境中通过 PyPI 或 Conda 安装 🤗 Diffusers。有关安装 [PyTorch](https://pytorch.org/get-started/locally/) 的更多详情，请参阅其官方文档。

### PyTorch

使用 `pip`（官方包）：

```bash
pip install --upgrade diffusers[torch]
```

使用 `conda`（社区维护）：

```sh
conda install -c conda-forge diffusers
```

### Apple Silicon (M1/M2) 支持

请参阅[在 Apple Silicon 上使用 Stable Diffusion](https://huggingface.co/docs/diffusers/optimization/mps) 指南。

## 快速上手

使用 🤗 Diffusers 生成结果非常简单。要从文本生成图像，只需使用 `from_pretrained` 方法加载任意预训练扩散模型（可在 [Hub](https://huggingface.co/models?library=diffusers&sort=downloads) 浏览超过 30,000 个模型检查点）：

```python
from diffusers import DiffusionPipeline
import torch

pipeline = DiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", dtype=torch.float16)
pipeline.to("cuda")
pipeline("An image of a squirrel in Picasso style").images[0]
```

也可以深入调用模型与调度器工具箱，自行构建扩散系统：

```python
from diffusers import DDPMScheduler, UNet2DModel
from PIL import Image
import torch

scheduler = DDPMScheduler.from_pretrained("google/ddpm-cat-256")
model = UNet2DModel.from_pretrained("google/ddpm-cat-256").to("cuda")
scheduler.set_timesteps(50)

sample_size = model.config.sample_size
noise = torch.randn((1, 3, sample_size, sample_size), device="cuda")
input = noise

for t in scheduler.timesteps:
    with torch.no_grad():
        noisy_residual = model(input, t).sample
        prev_noisy_sample = scheduler.step(noisy_residual, t, input).prev_sample
        input = prev_noisy_sample

image = (input / 2 + 0.5).clamp(0, 1)
image = image.cpu().permute(0, 2, 3, 1).numpy()[0]
image = Image.fromarray((image * 255).round().astype("uint8"))
image
```

欢迎查看[快速上手教程](https://huggingface.co/docs/diffusers/quicktour)，立即开启扩散模型之旅！

## 如何浏览文档

| **文档** | **能够学到什么？** |
|---------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [快速上手 (Quickstart)](https://huggingface.co/docs/diffusers/quicktour) | 涵盖加载管线、生成结果以及应用常见推理优化的基础速成课程。 |
| [模型加载 (Loading)](https://huggingface.co/docs/diffusers/using-diffusers/loading) | 介绍如何加载与配置库中所有组件（管线、模型和调度器），以及如何使用不同调度器。 |
| [模块化 Diffusers (Modular Diffusers)](https://huggingface.co/docs/diffusers/main/en/modular_diffusers/overview) | 从模块化管线组件构建灵活的扩散系统。 |
| [性能优化 (Optimization)](https://huggingface.co/docs/diffusers/optimization/fp16) | 介绍如何优化扩散模型以实现更快的运行速度与更低的显存占用。 |
| [模型训练 (Training)](https://huggingface.co/docs/diffusers/training/overview) | 介绍如何使用不同的训练技术针对各类任务训练扩散模型。 |
## 贡献指南

我们 ❤️ 来自开源社区的贡献！
如需为本库做出贡献，请参阅[贡献指南](https://huggingface.co/docs/diffusers/main/en/conceptual/contribution)。
如果使用 AI 智能体，请先引导其阅读 [`.ai/`](https://github.com/huggingface/diffusers/tree/main/.ai) 中的项目规范（可通过 `claude plugin marketplace add huggingface/diffusers` 作为插件安装，或通过 `diffusers-cli skills add <name>` 逐个安装技能）—— 详见[使用 AI 智能体编程](https://huggingface.co/docs/diffusers/main/en/conceptual/contribution#coding-with-ai-agents)。
可以浏览 [Issues](https://github.com/huggingface/diffusers/issues) 寻找感兴趣的任务来为本库做出贡献。
- 查看 [contributions-welcome](https://github.com/huggingface/diffusers/issues?q=is%3Aopen+is%3Aissue+label%3Acontributions-welcome) 获取期待社区协助的问题列表
- 查看 [New model/pipeline](https://github.com/huggingface/diffusers/issues?q=is%3Aopen+is%3Aissue+label%3A%22New+pipeline%2Fmodel%22) 贡献全新的扩散模型或扩散管线
- 查看 [New scheduler](https://github.com/huggingface/diffusers/issues?q=is%3Aopen+is%3Aissue+label%3A%22New+scheduler%22)

也欢迎在公开 Discord 频道 <a href="https://discord.gg/G7tWnz98XR"><img alt="Join us on Discord" src="https://img.shields.io/discord/823813159592001537?color=5865F2&logo=discord&logoColor=white"></a> 中打个招呼 👋。大家在频道内讨论扩散模型前沿动态、互相协助解决贡献中的问题、交流个人项目或闲聊 ☕。


## 热门任务与管线

<table>
  <tr>
    <th>任务</th>
    <th>管线</th>
    <th>🤗 Hub</th>
  </tr>
  <tr style="border-top: 2px solid black">
    <td>无条件图像生成</td>
    <td><a href="https://huggingface.co/docs/diffusers/api/pipelines/ddpm"> DDPM </a></td>
    <td><a href="https://huggingface.co/google/ddpm-ema-church-256"> google/ddpm-ema-church-256 </a></td>
  </tr>
  <tr style="border-top: 2px solid black">
    <td>文本生成图像</td>
    <td><a href="https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/text2img">Stable Diffusion Text-to-Image</a></td>
      <td><a href="https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5"> stable-diffusion-v1-5/stable-diffusion-v1-5 </a></td>
  </tr>
  <tr>
    <td>文本生成图像</td>
    <td><a href="https://huggingface.co/docs/diffusers/api/pipelines/stable_unclip">unCLIP</a></td>
      <td><a href="https://huggingface.co/kakaobrain/karlo-v1-alpha"> kakaobrain/karlo-v1-alpha </a></td>
  </tr>
  <tr>
    <td>文本生成图像</td>
    <td><a href="https://huggingface.co/docs/diffusers/api/pipelines/deepfloyd_if">DeepFloyd IF</a></td>
      <td><a href="https://huggingface.co/DeepFloyd/IF-I-XL-v1.0"> DeepFloyd/IF-I-XL-v1.0 </a></td>
  </tr>
  <tr>
    <td>文本生成图像</td>
    <td><a href="https://huggingface.co/docs/diffusers/api/pipelines/kandinsky">Kandinsky</a></td>
      <td><a href="https://huggingface.co/kandinsky-community/kandinsky-2-2-decoder"> kandinsky-community/kandinsky-2-2-decoder </a></td>
  </tr>
  <tr style="border-top: 2px solid black">
    <td>文本引导图生图</td>
    <td><a href="https://huggingface.co/docs/diffusers/api/pipelines/controlnet">ControlNet</a></td>
      <td><a href="https://huggingface.co/lllyasviel/sd-controlnet-canny"> lllyasviel/sd-controlnet-canny </a></td>
  </tr>
  <tr>
    <td>文本引导图生图</td>
    <td><a href="https://huggingface.co/docs/diffusers/api/pipelines/pix2pix">InstructPix2Pix</a></td>
      <td><a href="https://huggingface.co/timbrooks/instruct-pix2pix"> timbrooks/instruct-pix2pix </a></td>
  </tr>
  <tr>
    <td>文本引导图生图</td>
    <td><a href="https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/img2img">Stable Diffusion Image-to-Image</a></td>
      <td><a href="https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5"> stable-diffusion-v1-5/stable-diffusion-v1-5 </a></td>
  </tr>
  <tr style="border-top: 2px solid black">
    <td>文本引导图像局部重绘</td>
    <td><a href="https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/inpaint">Stable Diffusion Inpainting</a></td>
      <td><a href="https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting"> stable-diffusion-v1-5/stable-diffusion-inpainting </a></td>
  </tr>
  <tr style="border-top: 2px solid black">
    <td>图像变体</td>
    <td><a href="https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/image_variation">Stable Diffusion Image Variation</a></td>
      <td><a href="https://huggingface.co/lambdalabs/sd-image-variations-diffusers"> lambdalabs/sd-image-variations-diffusers </a></td>
  </tr>
  <tr style="border-top: 2px solid black">
    <td>超分辨率</td>
    <td><a href="https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/upscale">Stable Diffusion Upscale</a></td>
      <td><a href="https://huggingface.co/stabilityai/stable-diffusion-x4-upscaler"> stabilityai/stable-diffusion-x4-upscaler </a></td>
  </tr>
  <tr>
    <td>超分辨率</td>
    <td><a href="https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/latent_upscale">Stable Diffusion Latent Upscale</a></td>
      <td><a href="https://huggingface.co/stabilityai/sd-x2-latent-upscaler"> stabilityai/sd-x2-latent-upscaler </a></td>
  </tr>
</table>

## 使用 🧨 Diffusers 的热门项目

- https://github.com/microsoft/TaskMatrix
- https://github.com/invoke-ai/InvokeAI
- https://github.com/InstantID/InstantID
- https://github.com/apple/ml-stable-diffusion
- https://github.com/Sanster/lama-cleaner
- https://github.com/IDEA-Research/Grounded-Segment-Anything
- https://github.com/ashawkey/stable-dreamfusion
- https://github.com/deep-floyd/IF
- https://github.com/bentoml/BentoML
- https://github.com/bmaltais/kohya_ss
- 以及另外 14,000+ 个出色的 GitHub 代码仓库 💪

感谢您的使用 ❤️。

## 致谢

本库凝聚了众多不同作者的前期研究与开发成果，没有他们卓越的研究与实现，本库无从诞生。我们特别感谢以下项目在开发过程中提供的宝贵帮助，正因如此 Diffusers 的 API 才能如此完善：

- @CompVis 的潜在扩散模型库，详见[此处](https://github.com/CompVis/latent-diffusion)
- @hojonathanho 的原始 DDPM 实现，详见[此处](https://github.com/hojonathanho/diffusion)，以及 @pesser 极具价值的 PyTorch 移植版本，详见[此处](https://github.com/pesser/pytorch_diffusion)
- @ermongroup 的 DDIM 实现，详见[此处](https://github.com/ermongroup/ddim)
- @yang-song 的 Score-VE 与 Score-VP 实现，详见[此处](https://github.com/yang-song/score_sde_pytorch)

同时感谢 @heejkoo 整理的极具参考价值的扩散模型论文、代码与资源综述（详见[此处](https://github.com/heejkoo/Awesome-Diffusion-Models)），以及 @crowsonkb 和 @rromb 提供的富有价值的讨论与见解。

## 引用

```bibtex
@misc{von-platen-etal-2022-diffusers,
  author = {Patrick von Platen and Suraj Patil and Anton Lozhkov and Pedro Cuenca and Nathan Lambert and Kashif Rasul and Mishig Davaadorj and Dhruv Nair and Sayak Paul and William Berman and Yiyi Xu and Steven Liu and Thomas Wolf},
  title = {Diffusers: State-of-the-art diffusion models},
  year = {2022},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/huggingface/diffusers}}
}
```
