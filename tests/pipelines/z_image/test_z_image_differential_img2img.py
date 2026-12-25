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

import importlib.util
import os
import random

import torch

from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, ZImageTransformer2DModel

from ...testing_utils import floats_tensor


def _load_differential_pipeline_cls():
    path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "..",
        "examples",
        "community",
        "pipeline_z_image_differential_img2img.py",
    )
    spec = importlib.util.spec_from_file_location("pipeline_z_image_differential_img2img", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ZImageDifferentialImg2ImgPipeline


def _build_tiny_pipeline():
    torch.manual_seed(0)
    transformer = ZImageTransformer2DModel(
        all_patch_size=(2,),
        all_f_patch_size=(1,),
        in_channels=16,
        dim=32,
        n_layers=2,
        n_refiner_layers=1,
        n_heads=2,
        n_kv_heads=2,
        norm_eps=1e-5,
        qk_norm=True,
        cap_feat_dim=16,
        rope_theta=256.0,
        t_scale=1000.0,
        axes_dims=[8, 4, 4],
        axes_lens=[256, 32, 32],
    )
    with torch.no_grad():
        transformer.x_pad_token.copy_(torch.ones_like(transformer.x_pad_token.data))
        transformer.cap_pad_token.copy_(torch.ones_like(transformer.cap_pad_token.data))

    torch.manual_seed(0)
    vae = AutoencoderKL(
        in_channels=3,
        out_channels=3,
        down_block_types=["DownEncoderBlock2D", "DownEncoderBlock2D"],
        up_block_types=["UpDecoderBlock2D", "UpDecoderBlock2D"],
        block_out_channels=[32, 64],
        layers_per_block=1,
        latent_channels=16,
        norm_num_groups=32,
        sample_size=32,
        scaling_factor=0.3611,
        shift_factor=0.1159,
    )

    scheduler = FlowMatchEulerDiscreteScheduler()
    pipeline_cls = _load_differential_pipeline_cls()
    pipe = pipeline_cls(
        scheduler=scheduler,
        vae=vae,
        text_encoder=None,
        tokenizer=None,
        transformer=transformer,
    )
    pipe.set_progress_bar_config(disable=True)
    return pipe


def test_differential_img2img_batched_when_batch_ne_steps():
    pipe = _build_tiny_pipeline()
    prompt_embed = floats_tensor((4, 16), rng=random.Random(0))
    image = floats_tensor((2, 3, 32, 32), rng=random.Random(1))
    masks = torch.cat([torch.zeros((1, 1, 32, 32)), torch.ones((1, 1, 32, 32))], dim=0)

    out_batch = pipe(
        prompt=None,
        prompt_embeds=[prompt_embed.clone(), prompt_embed.clone()],
        image=image,
        mask_image=masks,
        strength=1.0,
        height=32,
        width=32,
        num_inference_steps=4,
        guidance_scale=0.0,
        generator=torch.Generator("cpu").manual_seed(0),
        output_type="pt",
    ).images
    assert out_batch.shape == (2, 3, 32, 32)

    out_copies = pipe(
        prompt=None,
        prompt_embeds=[prompt_embed.clone()],
        image=image[:1],
        mask_image=masks[:1],
        strength=1.0,
        height=32,
        width=32,
        num_inference_steps=4,
        guidance_scale=0.0,
        num_images_per_prompt=2,
        generator=torch.Generator("cpu").manual_seed(0),
        output_type="pt",
    ).images
    assert out_copies.shape == (2, 3, 32, 32)


def test_differential_img2img_batched_masks_stay_isolated_per_sample():
    pipe = _build_tiny_pipeline()
    batch_size = 4
    num_inference_steps = 4

    prompt_embed = floats_tensor((4, 16), rng=random.Random(0))
    base_image = floats_tensor((1, 3, 32, 32), rng=random.Random(1))
    images = base_image.repeat(batch_size, 1, 1, 1)

    masks_a = torch.cat(
        [
            torch.ones((1, 1, 32, 32)),
            torch.zeros((batch_size - 1, 1, 32, 32)),
        ],
        dim=0,
    )
    masks_b = torch.ones((batch_size, 1, 32, 32))

    common_kwargs = {
        "prompt": None,
        "image": images,
        "strength": 1.0,
        "height": 32,
        "width": 32,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": 0.0,
        "output_type": "pt",
    }

    out_a = pipe(
        prompt_embeds=[prompt_embed.clone() for _ in range(batch_size)],
        mask_image=masks_a,
        generator=torch.Generator("cpu").manual_seed(0),
        **common_kwargs,
    ).images

    out_b = pipe(
        prompt_embeds=[prompt_embed.clone() for _ in range(batch_size)],
        mask_image=masks_b,
        generator=torch.Generator("cpu").manual_seed(0),
        **common_kwargs,
    ).images

    assert out_a.shape == (batch_size, 3, 32, 32)
    # Sample 0 has mask=1.0 in both calls, so its output must be unaffected by other samples' masks.
    assert torch.allclose(out_a[0], out_b[0], atol=1e-5)
    # Sample 1 differs (mask=0.0 vs mask=1.0), confirming the mask actually affects denoising.
    assert (out_a[1] - out_b[1]).abs().max() > 1e-2
