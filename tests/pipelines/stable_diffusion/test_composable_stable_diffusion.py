# coding=utf-8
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

import sys
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel

from ...testing_utils import torch_device


sys.path.append(str(Path(__file__).resolve().parents[3] / "examples" / "community"))
from composable_stable_diffusion import ComposableStableDiffusionPipeline  # noqa: E402


def _create_pipeline():
    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        block_out_channels=(32, 64),
        layers_per_block=2,
        sample_size=32,
        in_channels=4,
        out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim=32,
    )
    vae = AutoencoderKL(
        block_out_channels=[32, 64],
        in_channels=3,
        out_channels=3,
        down_block_types=["DownEncoderBlock2D"] * 2,
        up_block_types=["UpDecoderBlock2D"] * 2,
        latent_channels=4,
    )
    text_encoder = CLIPTextModel(
        CLIPTextConfig(
            bos_token_id=0,
            eos_token_id=2,
            hidden_size=32,
            intermediate_size=37,
            layer_norm_eps=1e-05,
            num_attention_heads=4,
            num_hidden_layers=5,
            pad_token_id=1,
            vocab_size=1000,
        )
    )
    tokenizer = CLIPTokenizer.from_pretrained("hf-internal-testing/tiny-random-clip")
    scheduler = DDIMScheduler(beta_schedule="scaled_linear", clip_sample=False, set_alpha_to_one=False, steps_offset=1)
    pipeline = ComposableStableDiffusionPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        scheduler=scheduler,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    pipeline.set_progress_bar_config(disable=True)
    return pipeline.to(torch_device)


def _call_kwargs():
    return {
        "num_inference_steps": 2,
        "guidance_scale": 7.5,
        "output_type": "np",
        "height": 16,
        "width": 16,
    }


def test_batched_prompts_match_single_calls():
    pipeline = _create_pipeline()
    prompts = ["a red cube", "a blue sphere on green grass"]
    latents = torch.randn((2, 4, 8, 8), generator=torch.Generator().manual_seed(0))

    batched = pipeline(prompts, latents=latents.clone(), **_call_kwargs()).images
    for i, prompt in enumerate(prompts):
        single = pipeline(prompt, latents=latents[i : i + 1].clone(), **_call_kwargs()).images[0]
        np.testing.assert_allclose(batched[i], single, atol=1e-4, rtol=0)


def test_num_images_per_prompt_matches_single_calls():
    pipeline = _create_pipeline()
    prompt = "a red cube"
    latents = torch.randn((2, 4, 8, 8), generator=torch.Generator().manual_seed(0))

    batched = pipeline(prompt, num_images_per_prompt=2, latents=latents.clone(), **_call_kwargs()).images
    for i in range(2):
        single = pipeline(prompt, latents=latents[i : i + 1].clone(), **_call_kwargs()).images[0]
        np.testing.assert_allclose(batched[i], single, atol=1e-4, rtol=0)
