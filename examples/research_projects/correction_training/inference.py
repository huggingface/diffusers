# Copyright 2026 The HuggingFace Team. All rights reserved.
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
from pathlib import Path

import torch

from diffusers import ModularPipeline


def main():
    parser = argparse.ArgumentParser(description="Generate an image with Correction Training remote blocks.")
    parser.add_argument("--model", required=True, help="Converted local package or Hub repository.")
    parser.add_argument("--class_label", type=int, default=207)
    parser.add_argument("--num_inference_steps", type=int)
    parser.add_argument("--corrections_per_step", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=Path("sample.png"))
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Allow execution of the model's custom code.",
    )
    arguments = parser.parse_args()

    pipeline = ModularPipeline.from_pretrained(arguments.model, trust_remote_code=arguments.trust_remote_code)
    pipeline.load_components(dtype=torch.float32, trust_remote_code=arguments.trust_remote_code)
    pipeline.to(arguments.device)

    sampling_arguments = {}
    if arguments.num_inference_steps is not None:
        sampling_arguments["num_inference_steps"] = arguments.num_inference_steps
    if arguments.corrections_per_step is not None:
        sampling_arguments["corrections_per_step"] = arguments.corrections_per_step

    images = pipeline(
        class_labels=[arguments.class_label],
        generator=torch.Generator("cpu").manual_seed(arguments.seed),
        output="images",
        **sampling_arguments,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(arguments.output)


if __name__ == "__main__":
    main()
