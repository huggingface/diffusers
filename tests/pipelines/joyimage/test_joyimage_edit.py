# Copyright 2025 The HuggingFace Team.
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

import inspect
from unittest.mock import patch

import pytest
import torch
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

from diffusers import (
    AutoencoderKLWan,
    FlowMatchEulerDiscreteScheduler,
    JoyImageEditPipeline,
    JoyImageEditTransformer3DModel,
)

from ...testing_utils import enable_full_determinism
from ..pipeline_params import TEXT_GUIDED_IMAGE_VARIATION_PARAMS
from ..testing_utils import BasePipelineTesterConfig, MemoryTesterMixin, PipelineTesterMixin


enable_full_determinism()


class JoyImageEditPipelineTesterConfig(BasePipelineTesterConfig):
    pipeline_class = JoyImageEditPipeline
    required_input_params_in_call_signature = TEXT_GUIDED_IMAGE_VARIATION_PARAMS
    batch_input_params = frozenset(["prompt", "image"])
    output_shape = (3, 32, 32)

    @pytest.fixture(autouse=True, scope="class")
    @classmethod
    def tiny_resolution_bucket(cls):
        """Pin the resolution bucket to the dummy 32x32 resolution.

        `JoyImageEditImageProcessor` resolves its working resolution through `find_best_bucket`, which only knows
        the 1024 bucket list, so an unpatched pipeline would upscale the dummy inputs to ~1024x1024.
        """
        with patch("diffusers.pipelines.joyimage.image_processor.find_best_bucket", return_value=(32, 32)):
            yield

    def get_dummy_components(self):
        tiny_ckpt_id = "huangfeice/tiny-random-Qwen3VLForConditionalGeneration"

        torch.manual_seed(0)
        transformer = JoyImageEditTransformer3DModel(
            patch_size=[1, 2, 2],
            in_channels=16,
            hidden_size=32,
            num_attention_heads=2,
            text_dim=16,
            num_layers=1,
            rope_dim_list=[4, 6, 6],
            theta=256,
        )

        torch.manual_seed(0)
        vae = AutoencoderKLWan(
            base_dim=3,
            z_dim=16,
            dim_mult=[1, 1, 1, 1],
            num_res_blocks=1,
            temperal_downsample=[False, True, True],
        )

        scheduler = FlowMatchEulerDiscreteScheduler()

        processor = Qwen3VLProcessor.from_pretrained(tiny_ckpt_id)
        processor.image_processor.min_pixels = 4 * 28 * 28
        processor.image_processor.max_pixels = 4 * 28 * 28

        text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(tiny_ckpt_id)
        text_encoder.resize_token_embeddings(len(processor.tokenizer))

        return {
            "transformer": transformer,
            "vae": vae,
            "scheduler": scheduler,
            "text_encoder": text_encoder,
            "tokenizer": processor.tokenizer,
            "processor": processor,
        }

    def get_dummy_inputs(self):
        return {
            "prompt": "a cat sitting on a bench",
            "image": Image.new("RGB", (32, 32)),
            "generator": self.get_generator(0),
            "num_inference_steps": 2,
            "guidance_scale": 1.0,
            "height": 32,
            "width": 32,
            "max_sequence_length": 16,
            # Request torch outputs so tests compare torch tensors directly (see `BasePipelineTesterConfig`).
            # Note `"pt"` images are `(batch, channels, height, width)`, unlike `"np"` (`(batch, h, w, c)`).
            "output_type": "pt",
        }


class TestJoyImageEditPipeline(JoyImageEditPipelineTesterConfig, PipelineTesterMixin):
    pass


class TestJoyImageEditPipelineMemory(JoyImageEditPipelineTesterConfig, MemoryTesterMixin):
    """Memory optimization tests (CPU offload, group offload, layerwise casting) for the JoyImage Edit pipeline."""


class TestJoyImageEditPipelineBatching(JoyImageEditPipelineTesterConfig):
    """Regression tests for #15569 (batched prompts / `num_images_per_prompt > 1`)."""

    def test_reference_images_repeated_per_prompt_and_mask_passed(self):
        components = self.get_dummy_components()
        pipe = self.pipeline_class(
            **{k: v for k, v in components.items() if k in inspect.signature(self.pipeline_class.__init__).parameters}
        )
        pipe.set_progress_bar_config(disable=True)

        # Record the reference-image batch handed to the VAE (black image -> mean -1, white -> +1).
        vae_means = []
        original_encode = pipe.vae.encode

        def record_encode(x, *args, **kwargs):
            vae_means.extend(round(v, 2) for v in x.flatten(1).mean(1).tolist())
            return original_encode(x, *args, **kwargs)

        pipe.vae.encode = record_encode

        # Record the encoder attention mask handed to the transformer.
        transformer_masks = []
        handle = pipe.transformer.register_forward_hook(
            lambda module, args, kwargs, output: transformer_masks.append(kwargs.get("encoder_attention_mask")),
            with_kwargs=True,
        )
        try:
            pipe(
                prompt=["make it red", "make it blue"],
                image=[Image.new("RGB", (32, 32), (0, 0, 0)), Image.new("RGB", (32, 32), (255, 255, 255))],
                num_images_per_prompt=2,
                num_inference_steps=1,
                guidance_scale=1.0,
                height=32,
                width=32,
                output_type="pt",
                generator=torch.Generator().manual_seed(0),
            )
        finally:
            handle.remove()

        # Prompt order is [p0, p0, p1, p1], so the reference images must be [img0, img0, img1, img1],
        # not the tiled [img0, img1, img0, img1].
        assert vae_means == pytest.approx([-1.0, -1.0, 1.0, 1.0], abs=0.01)
        assert transformer_masks, "transformer was not called"
        assert all(mask is not None and mask.shape[0] == 4 for mask in transformer_masks)
