# Copyright 2026 The AnyFlow Team, NVIDIA Corp., and The HuggingFace Team. All rights reserved.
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
"""Convert an official AnyFlow 2.0 `.pt` EMA LoRA checkpoint into a standard PEFT / Diffusers safetensors adapter."""

import argparse
import json
import pathlib
import re

import torch
from safetensors.torch import save_file


_ADAPTER_PATTERN = re.compile(r"\.(lora_[AB])\.[^.]+\.weight$")


def convert_anyflow2_lora(input_path: pathlib.Path, output_dir: pathlib.Path, rank: int = 256, alpha: int = 256):
    raw = torch.load(str(input_path), map_location="cpu", weights_only=True)
    state = raw["ema"] if isinstance(raw, dict) and "ema" in raw else raw

    converted = {}
    target_modules = set()
    for key, tensor in state.items():
        new_key = _ADAPTER_PATTERN.sub(r".\1.weight", key)
        if not new_key.startswith("base_model.model."):
            new_key = "base_model.model." + new_key
        converted[new_key] = tensor.contiguous()
        if ".lora_A." in new_key:
            mod = new_key.removeprefix("base_model.model.").split(".lora_A.")[0]
            target_modules.add(mod)
            rank = int(tensor.shape[0])

    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(converted, str(output_dir / "adapter_model.safetensors"))

    adapter_config = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": sorted(target_modules),
    }
    (output_dir / "adapter_config.json").write_text(json.dumps(adapter_config, indent=2) + "\n")
    print(f"Converted {len(converted)} LoRA tensors (rank={rank}, modules={len(target_modules)}) -> {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_path", type=pathlib.Path, required=True, help="Path to released AnyFlow2 .pt LoRA.")
    parser.add_argument(
        "--output_dir", type=pathlib.Path, required=True, help="Output directory for PEFT safetensors."
    )
    parser.add_argument("--rank", type=int, default=256)
    parser.add_argument("--alpha", type=int, default=256)
    args = parser.parse_args()
    convert_anyflow2_lora(args.input_path, args.output_dir, rank=args.rank, alpha=args.alpha)


if __name__ == "__main__":
    main()
