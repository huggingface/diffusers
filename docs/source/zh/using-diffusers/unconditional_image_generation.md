<!--Copyright 2025 The HuggingFace Team. All rights reserved.

根据 Apache License 2.0 许可证（以下简称"许可证"）授权；
除非符合许可证要求，否则不得使用本文件。
您可以通过以下链接获取许可证副本：

http://www.apache.org/licenses/LICENSE-2.0

除非适用法律要求或书面同意，本软件按"原样"分发，
无任何明示或暗示的担保或条件。详见许可证中关于权限和限制的具体规定。
-->

# 无条件图像生成

[[open-in-colab]]

无条件图像生成会生成看起来像从模型训练数据集中随机采样得到的图像，因为去噪过程不受文本或图像等任何额外上下文的引导。

要开始使用，请用 [`DiffusionPipeline`] 加载 [anton-l/ddpm-butterflies-128](https://huggingface.co/anton-l/ddpm-butterflies-128) 检查点来生成蝴蝶图像。[`DiffusionPipeline`] 会下载并缓存生成图像所需的所有模型组件。

```py
from diffusers import DiffusionPipeline

generator = DiffusionPipeline.from_pretrained("anton-l/ddpm-butterflies-128").to("cuda")  # or "mps", "xpu", "cpu"
image = generator().images[0]
image
```

> [!TIP]
> 想生成其他内容的图像？请查看训练[指南](../training/unconditional_training)，了解如何训练模型来生成你自己的图像。

输出图像是一个 [`PIL.Image`](https://pillow.readthedocs.io/en/stable/reference/Image.html?highlight=image#the-image-class) 对象，可以保存：

```py
image.save("generated_image.png")
```

你还可以尝试调整 `num_inference_steps` 参数，它控制去噪步数。更多去噪步数通常会生成更高质量的图像，但耗时更长。可以自由调整此参数，观察它对图像质量的影响。

```py
image = generator(num_inference_steps=100).images[0]
image
```

试试下面的 Space 来生成一张蝴蝶图像吧！

<iframe
	src="https://stevhliu-unconditional-image-generation.hf.space"
	frameborder="0"
	width="850"
	height="500"
></iframe>
