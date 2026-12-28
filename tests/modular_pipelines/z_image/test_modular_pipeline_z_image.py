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

import random

import numpy as np
import PIL.Image
import pytest

from diffusers.modular_pipelines import ZImageAutoBlocks, ZImageModularPipeline

from ...testing_utils import floats_tensor, torch_device
from ..testing_utils import (
    BaseModularPipelineTesterConfig,
    ModularLoadingTesterMixin,
    ModularMemoryTesterMixin,
    ModularPipelineTesterMixin,
    ModularWorkflowTesterMixin,
)


ZIMAGE_WORKFLOWS = {
    "text2image": [
        ("text_encoder", "ZImageTextEncoderStep"),
        ("denoise.input", "ZImageTextInputStep"),
        ("denoise.prepare_latents", "ZImagePrepareLatentsStep"),
        ("denoise.set_timesteps", "ZImageSetTimestepsStep"),
        ("denoise.denoise", "ZImageDenoiseStep"),
        ("decode", "ZImageVaeDecoderStep"),
    ],
    "image2image": [
        ("text_encoder", "ZImageTextEncoderStep"),
        ("vae_encoder", "ZImageVaeImageEncoderStep"),
        ("denoise.input", "ZImageTextInputStep"),
        ("denoise.additional_inputs", "ZImageAdditionalInputsStep"),
        ("denoise.prepare_latents", "ZImagePrepareLatentsStep"),
        ("denoise.set_timesteps", "ZImageSetTimestepsStep"),
        ("denoise.set_timesteps_with_strength", "ZImageSetTimestepsWithStrengthStep"),
        ("denoise.prepare_latents_with_image", "ZImagePrepareLatentswithImageStep"),
        ("denoise.denoise", "ZImageDenoiseStep"),
        ("decode", "ZImageVaeDecoderStep"),
    ],
}


class ZImageModularPipelineTesterConfig(BaseModularPipelineTesterConfig):
    pipeline_class = ZImageModularPipeline
    pipeline_blocks_class = ZImageAutoBlocks
    pretrained_model_name_or_path = "hf-internal-testing/tiny-zimage-modular-pipe"
    expected_latents_shape = (1, 16, 16, 16)
    params = frozenset(["prompt", "height", "width"])
    batch_params = frozenset(["prompt"])
    expected_workflow_blocks = ZIMAGE_WORKFLOWS

    def get_dummy_inputs(self, seed=0):
        generator = self.get_generator(seed)
        inputs = {
            "prompt": "A painting of a squirrel eating a burger",
            "generator": generator,
            "num_inference_steps": 2,
            "height": 32,
            "width": 32,
            "max_sequence_length": 16,
            "output_type": "pt",
        }
        return inputs


class TestZImageModularPipelineFast(ZImageModularPipelineTesterConfig, ModularPipelineTesterMixin):
    def test_inference_batch_single_identical(self):
        super().test_inference_batch_single_identical(expected_max_diff=5e-3)


class ZImageImage2ImageModularPipelineTesterConfig(ZImageModularPipelineTesterConfig):
    params = frozenset(["prompt", "height", "width", "image", "strength"])
    batch_params = frozenset(["prompt", "image"])

    def get_dummy_inputs(self, seed=0):
        inputs = super().get_dummy_inputs(seed=seed)
        image = floats_tensor((1, 3, 32, 32), rng=random.Random(seed)).permute(0, 2, 3, 1)[0]
        inputs["image"] = PIL.Image.fromarray(np.uint8(image * 255)).convert("RGB")
        inputs["strength"] = 0.6
        # with 2 steps at this strength the output does not depend on the image
        inputs["num_inference_steps"] = 4
        return inputs


class TestZImageImage2ImageModularPipelineFast(
    ZImageImage2ImageModularPipelineTesterConfig, ModularPipelineTesterMixin
):
    def test_inference_batch_single_identical(self):
        super().test_inference_batch_single_identical(expected_max_diff=5e-3)

    def test_generator_list_needs_one_image_per_output(self):
        # the image latents are sampled once per image, so 4 generators (one per output) cannot be used for 2 images
        pipe = self.get_pipeline().to(torch_device)
        inputs = self.get_dummy_inputs()
        inputs["prompt"] = 2 * [inputs["prompt"]]
        inputs["image"] = 2 * [inputs["image"]]
        inputs["generator"] = [self.get_generator(i) for i in range(4)]
        with pytest.raises(ValueError, match="Pass a single generator instead"):
            pipe(**inputs, num_images_per_prompt=2, output=self.output_name)


class TestZImageModularPipelineLoading(ZImageModularPipelineTesterConfig, ModularLoadingTesterMixin):
    pass


class TestZImageModularPipelineWorkflow(ZImageModularPipelineTesterConfig, ModularWorkflowTesterMixin):
    pass


class TestZImageModularPipelineMemory(ZImageModularPipelineTesterConfig, ModularMemoryTesterMixin):
    pass
