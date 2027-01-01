<!--Copyright 2025 The HuggingFace Team. All rights reserved.

根据 Apache License 2.0 许可证（以下简称"许可证"）授权；
除非符合许可证要求，否则不得使用本文件。
您可以通过以下链接获取许可证副本：

http://www.apache.org/licenses/LICENSE-2.0

除非适用法律要求或书面同意，本软件按"原样"分发，
无任何明示或暗示的担保或条件。详见许可证中关于权限和限制的具体规定。
-->

# FreeU

[FreeU](https://huggingface.co/papers/2309.11497) 通过重新平衡 UNet 解码器从主干特征（backbone features）与跳跃连接特征（skip-connection features）中汲取信息的比例，来提升图像细节。跳跃连接可能会盖过主干的语义特征，从而在输出中产生不自然的细节。FreeU 无需训练，你可以在推理时针对文本生成图像和文本生成视频管道自由开启或关闭它。

> [!NOTE]
> FreeU 仅适用于基于 UNet 的管道，如 Stable Diffusion、SDXL 和 AnimateDiff。基于 Transformer 的管道（如 Flux 或 Qwen-Image）不支持 FreeU。

在管道上调用 [`~pipelines.StableDiffusionMixin.enable_freeu`] 方法并配置缩放系数。`b1` 和 `b2` 用于放大主干特征，`s1` 和 `s2` 用于抑制跳跃连接特征。其中的 `1` 和 `2` 指的是 UNet 解码器的前两个上采样阶段。不同模型的参考超参数请参阅 [FreeU](https://github.com/ChenyangSi/FreeU#parameters) 仓库。

先使用某个模型在仓库中给出的取值。若要针对其他模型调优，请保持 `s1=0.9` 和 `s2=0.2`，先调整 `b1` 和 `b2`。将四个系数全部设为 `1.0` 等同于关闭 FreeU。较大的 `b` 值会增强效果，但可能使精细纹理过度平滑，而降低 `s1` 和 `s2` 可以抵消这一点。

```py
import torch
from diffusers import DiffusionPipeline

pipeline = DiffusionPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0", dtype=torch.float16,
).to("cuda")  # or "mps", "xpu", "cpu"
pipeline.enable_freeu(s1=0.9, s2=0.2, b1=1.3, b2=1.4)
generator = torch.Generator(device="cpu").manual_seed(13)
prompt = "A squirrel eating a burger"
image = pipeline(prompt, generator=generator).images[0]
image
```

<div class="flex gap-4">
  <div>
    <img class="rounded-xl" src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/sdxl-no-freeu.png"/>
    <figcaption class="mt-2 text-center text-sm text-gray-500">FreeU 已关闭</figcaption>
  </div>
  <div>
    <img class="rounded-xl" src="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/sdxl-freeu.png"/>
    <figcaption class="mt-2 text-center text-sm text-gray-500">FreeU 已开启</figcaption>
  </div>
</div>

调用 [`~pipelines.StableDiffusionMixin.disable_freeu`] 方法可关闭 FreeU。

```py
pipeline.disable_freeu()
```

## 下一步

- 查看 [`~pipelines.StableDiffusionMixin.enable_freeu`] API 参考以获取完整的参数说明。
- 使用 [AnimateDiff](../api/pipelines/animatediff) 在视频上体验 FreeU。
