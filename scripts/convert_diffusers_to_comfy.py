# Copyright 2026 HuggingFace Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import json
import re
from fnmatch import fnmatchcase
from pathlib import Path

import torch
from comfy_kitchen.tensor import QuantizedTensor
from safetensors.torch import save_file

from diffusers import AutoModel
from diffusers.loaders.single_file_model import _get_single_file_loadable_mapping_class
from diffusers.quantizers.comfy.comfy_quantizer import COMFY_FORMATS
from diffusers.utils.torch_utils import get_device


CONVROT_GROUP_SIZE = 256
FORMATS = ("int8_tensorwise", "float8_e4m3fn", "float8_e5m2", "nvfp4", "mxfp8", "bf16")


@torch.no_grad()
def convert_diffusers_to_comfy(
    model_id, output, subfolder=None, quant_format="int8_tensorwise", device="cpu", layer_formats=()
):
    output = Path(output)
    if output.suffix != ".safetensors":
        raise ValueError("The output filename must end in .safetensors.")
    if output.exists():
        raise FileExistsError(output)
    rules = [("*", quant_format), *layer_formats]
    for _, fmt in rules:
        if fmt not in FORMATS:
            raise ValueError(f"Unsupported format {fmt!r}. Choose from {', '.join(FORMATS)}.")

    model = AutoModel.from_pretrained(str(model_id), subfolder=subfolder, dtype=torch.bfloat16)
    if _get_single_file_loadable_mapping_class(type(model)) is None:
        raise ValueError(f"{type(model).__name__} does not support from_single_file().")
    if getattr(model, "is_quantized", False):
        raise ValueError("Conversion requires a floating-point model.")

    state_dict = model.state_dict()
    linears = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear) or module.weight.dtype == torch.float32:
            continue
        if any(re.search(pattern, name) for pattern in model._skip_layerwise_casting_patterns or ()):
            continue
        linears.append(name)
    del model

    formats = {}
    for pattern, fmt in rules:
        matches = [name for name in linears if fnmatchcase(name, pattern)]
        if not matches:
            raise ValueError(f"Pattern {pattern!r} did not match any eligible linear layers.")
        for name in matches:
            formats[name] = fmt

    layers = {}
    for name, fmt in formats.items():
        key = f"{name}.weight"
        if fmt == "bf16":
            continue
        if fmt == "int8_tensorwise" and any(dim % 4 for dim in state_dict[key].shape):
            continue

        layout, storage_dtype, _ = COMFY_FORMATS[fmt]
        weight = state_dict.pop(key).to(device)
        kwargs = {}
        if fmt == "int8_tensorwise":
            kwargs["per_channel"] = True
            if weight.shape[1] % CONVROT_GROUP_SIZE == 0:
                kwargs.update(convrot=True, convrot_groupsize=CONVROT_GROUP_SIZE)
        elif layout == "TensorCoreFP8Layout":
            kwargs["dtype"] = storage_dtype

        quantized = QuantizedTensor.from_float(weight, layout, **kwargs)
        state_dict.update({k: v.cpu() for k, v in quantized.state_dict(key).items()})
        layers[name] = {"format": fmt}
        if fmt == "int8_tensorwise" and quantized.params.convrot:
            layers[name].update(convrot=True, convrot_groupsize=quantized.params.convrot_groupsize)

    if not layers:
        raise ValueError("No linear layers were quantized.")
    metadata = {"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": layers})}
    save_file(state_dict, output, metadata=metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_id")
    parser.add_argument("output")
    parser.add_argument("--subfolder")
    parser.add_argument("--device", default=get_device())
    parser.add_argument("--quant-format", choices=FORMATS, default="int8_tensorwise")
    parser.add_argument(
        "--layer-format",
        dest="layer_formats",
        action="append",
        nargs=2,
        metavar=("PATTERN", "FORMAT"),
        default=[],
        help="Override --quant-format for matching module names. Repeat for multiple shell patterns. The last match wins.",
    )
    convert_diffusers_to_comfy(**vars(parser.parse_args()))
