<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

-->

# Comfy Quantization

[Comfy Quants](https://github.com/Comfy-Org/comfy-quants) exports prequantized checkpoints with per-layer
quantization metadata. Diffusers reads each layer's format and uses
[Comfy-Kitchen](https://github.com/Comfy-Org/comfy-kitchen) for inference. A checkpoint can mix quantization
formats and floating-point layers.

Install the optional dependencies:

```bash
pip install "comfy-kitchen>=0.2.41" accelerate
```

## Load a checkpoint

Pass [`ComfyQuantizationConfig`] to `from_single_file`. Set `compute_dtype` to BF16 or FP16; the checkpoint
determines the quantization format of each layer.

```python
import torch
from diffusers import ComfyQuantizationConfig, ZImagePipeline, ZImageTransformer2DModel

transformer = ZImageTransformer2DModel.from_single_file(
    "https://huggingface.co/Comfy-Org/Z-Image-Turbo/blob/main/split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors",
    config="Tongyi-MAI/Z-Image-Turbo",
    subfolder="transformer",
    quantization_config=ComfyQuantizationConfig(compute_dtype=torch.bfloat16),
)
pipe = ZImagePipeline.from_pretrained(
    "Tongyi-MAI/Z-Image-Turbo", transformer=transformer, dtype=torch.bfloat16
)
pipe.enable_model_cpu_offload()
image = pipe(
    "A small orange cat sitting on a mossy stone wall in a mountain village",
    height=1024,
    width=1024,
    num_inference_steps=8,
    guidance_scale=0.0,
    generator=torch.Generator("cpu").manual_seed(0),
).images[0]
```

## Convert a Diffusers checkpoint

From a Diffusers checkout, run [convert_diffusers_to_comfy.py](https://github.com/huggingface/diffusers/blob/main/scripts/convert_diffusers_to_comfy.py) with a Hub model ID or local path. The script writes one safetensors file and keeps the Diffusers parameter names.

```bash
python scripts/convert_diffusers_to_comfy.py Tongyi-MAI/Z-Image-Turbo z-image-int8.safetensors --subfolder transformer
```

The script loads the model in BF16 and quantizes eligible linear layers one at a time. It leaves precision-sensitive layers in floating point. By default it uses INT8 and applies ConvRot when the input width is divisible by 256. Use `--quant-format` to select `float8_e4m3fn`, `float8_e5m2`, `nvfp4`, or `mxfp8`.

Pass the original model ID or local path as `config` so `from_single_file` can reconstruct the model. Include `subfolder` if the model's `config.json` is in a subfolder.

```python
from diffusers import ComfyQuantizationConfig, ZImageTransformer2DModel

transformer = ZImageTransformer2DModel.from_single_file(
    "z-image-int8.safetensors",
    config="Tongyi-MAI/Z-Image-Turbo",
    subfolder="transformer",
    quantization_config=ComfyQuantizationConfig(),
)
```

### Mix formats in one checkpoint

Use `--layer-format PATTERN FORMAT` to override `--quant-format` for eligible linear layers. Patterns match full Diffusers module names without `.weight`. Quote wildcards so the shell leaves them intact. If several patterns match, the last one wins.

```bash
python scripts/convert_diffusers_to_comfy.py Tongyi-MAI/Z-Image-Turbo z-image-mixed.safetensors \
    --subfolder transformer --quant-format int8_tensorwise \
    --layer-format 'layers.*.attention.*' float8_e4m3fn \
    --layer-format 'layers.*.feed_forward.*' nvfp4 \
    --layer-format 'layers.0.feed_forward.*' bf16
```

This keeps the first block's feed-forward layers in BF16. Other eligible layers outside the patterns use INT8. INT8 requires both linear dimensions to be multiples of four, so the script leaves incompatible layers in BF16.

To quantize only selected layers, set `--quant-format bf16` and specify their formats with `--layer-format`. Load the resulting file with the same `from_single_file` call as above. The loader reads each layer's format from the file.

## Validated formats

The quantizer reads each layer's uint8 JSON `comfy_quant` marker, or the `_quantization_metadata` entry in the safetensors header, and bundles the packed weight with its scales and other sidecar tensors before checkpoint conversion.


| Marker `format` | Stored weights | Associated tensors |
| --- | --- | --- |
| `float8_e4m3fn`, `float8_e5m2` | FP8 | Weight scale, optional activation scale |
| `int8_tensorwise` | INT8 | Scalar or row scales, optional ConvRot metadata |
| `nvfp4` | Packed FP4 | FP8 block scales and a tensor scale |
| `mxfp8` | FP8 | E8M0 block scales |
| `awq_w4a16` | Packed INT4 | Group scales and zero points |
| `svdquant_w4a4` | Packed INT4 | Group scales, low-rank projections and smoothing factors |
| `convrot_w4a4` | Packed INT4 | Row scales and rotation metadata |
| `asym_w4a8_int8`, `w6a8_int8` | Packed INT4 or INT6 | Group and channel scales, optional codebook and correction |

Checkpoint converters retain their usual weight splitting and concatenation. The quantized tensor keeps row
and block scales aligned without dequantizing the stored weights. Concatenation requires compatible
layouts and shared metadata. Input-feature splitting is unsupported.

One `ComfyLinear` dispatches through the weight's Kitchen layout. Layers marked `full_precision_matrix_mult`
use dequantized matrix multiplication. Unquantized layers use the compute dtype, and model FP32 exclusions
receive dequantized FP32 weights.

Kitchen selects an available execution backend. Hardware requirements differ by format; loading a checkpoint
does not guarantee native quantized acceleration on the current device.

### INT8 ConvRot

[ConvRot](https://arxiv.org/abs/2512.03673) rotates weights offline and activations at inference time to spread
activation outliers. Native `int8_tensorwise` checkpoints retain INT8 weights and FP32 scales. Rotated layers
include `convrot` and `convrot_groupsize` metadata. Both rotated and unrotated INT8 layers are supported.
