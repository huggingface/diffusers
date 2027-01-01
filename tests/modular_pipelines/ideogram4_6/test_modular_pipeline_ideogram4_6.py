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

import functools
import tempfile

import numpy as np
import pytest
import torch

from diffusers import Ideogram46AutoBlocks, Ideogram46ModularPipeline, Ideogram46Pipeline
from diffusers.image_processor import VaeImageProcessor
from diffusers.modular_pipelines.ideogram4_6.decoders import Ideogram46SnapbackStep
from diffusers.modular_pipelines.ideogram4_6.encoders import Ideogram46TextEncoderStep
from diffusers.pipelines.ideogram4_6.snapback import diff_snapback
from diffusers.utils import is_opencv_available, is_peft_available, is_peft_version

from ...pipelines.ideogram4_6.test_pipeline_ideogram4_6 import Ideogram46PipelineTesterConfig, random_image
from ...testing_utils import torch_device
from ..testing_utils import (
    BaseModularPipelineOutputMixin,
    BaseModularPipelineTesterConfig,
    ModularLoadingTesterMixin,
    ModularLoraTesterMixin,
    ModularMemoryTesterMixin,
    ModularPipelineTesterMixin,
    ModularWorkflowTesterMixin,
)


IDEOGRAM46_WORKFLOWS = {
    "text2image": [
        ("text_encoder", "Ideogram46TextEncoderStep"),
        ("denoise.input", "Ideogram46TextInputsStep"),
        ("denoise.prepare_latents", "Ideogram46PrepareLatentsStep"),
        ("denoise.set_timesteps", "Ideogram46SetTimestepsStep"),
        ("denoise.prepare_additional_inputs", "Ideogram46PrepareAdditionalInputsStep"),
        ("denoise.denoise", "Ideogram46DenoiseStep"),
        ("denoise.after_denoise", "Ideogram46AfterDenoiseStep"),
        ("decode", "Ideogram46DecodeStep"),
    ],
    "image2image": [
        ("reference_image_encoder", "Ideogram46ReferenceImageEncoderStep"),
        ("text_encoder", "Ideogram46ImageConditionedTextEncoderStep"),
        ("denoise.input", "Ideogram46TextInputsStep"),
        ("denoise.prepare_latents", "Ideogram46ImageConditionedPrepareLatentsStep"),
        ("denoise.set_timesteps", "Ideogram46SetTimestepsStep"),
        ("denoise.prepare_additional_inputs", "Ideogram46ImageConditionedPrepareAdditionalInputsStep"),
        ("denoise.denoise", "Ideogram46DenoiseStep"),
        ("denoise.after_denoise", "Ideogram46AfterDenoiseStep"),
        ("decode", "Ideogram46ImageConditionedDecodeStep"),
        ("snapback", "Ideogram46SnapbackStep"),
    ],
}

IDEOGRAM46_COMPONENTS = {
    "text_encoder": "Qwen3VLModel",
    "tokenizer": "Qwen2Tokenizer",
    "transformer": "Ideogram46Transformer2DModel",
    "scheduler": "FlowMatchEulerDiscreteScheduler",
    "vae": "AutoencoderKLFlux2",
    "image_processor": "VaeImageProcessor",
}
# The recommended sampler settings and the model's limits, as pipeline configs.
IDEOGRAM46_CONFIGS = {"max_sequence_length": 2048, "min_image_side": 256, "mu": 1.25, "std": 2.25, "alpha": 0.25}
IDEOGRAM46_INPUTS = {
    "num_images_per_prompt": 1,
    "latents": None,
    "attention_kwargs": None,
    "height": None,
    "width": None,
    "generator": None,
    "num_inference_steps": 12,
    "output_type": "pil",
}
IDEOGRAM46_WORKFLOW_DEFAULTS = {
    "text2image": {
        "components": IDEOGRAM46_COMPONENTS,
        "configs": IDEOGRAM46_CONFIGS,
        "required_inputs": ["prompt"],
        "inputs": IDEOGRAM46_INPUTS,
    },
    "image2image": {
        "components": IDEOGRAM46_COMPONENTS,
        "configs": IDEOGRAM46_CONFIGS,
        "required_inputs": ["prompt", "reference_images"],
        "inputs": IDEOGRAM46_INPUTS,
    },
}


@functools.cache
def tiny_repo() -> str:
    """A tiny Ideogram 4.6 dev checkpoint saved from the standard pipeline's dummy components."""
    path = tempfile.mkdtemp(prefix="tiny-ideogram4_6-")
    Ideogram46Pipeline(**Ideogram46PipelineTesterConfig().get_dummy_components()).save_pretrained(path)
    # Also save it as a modular repo (`modular_model_index.json`), which the loading tests read.
    pipe = Ideogram46AutoBlocks().init_pipeline(path)
    pipe.load_components(dtype=torch.float32)
    pipe.save_pretrained(path)
    return path


class Ideogram46ModularPipelineTesterConfig(BaseModularPipelineTesterConfig):
    pipeline_class = Ideogram46ModularPipeline
    pipeline_blocks_class = Ideogram46AutoBlocks
    # The plain VAE latent grid, the same form the reference image encoder hands to the denoise group.
    expected_latents_shape = (1, 4, 16, 16)
    params = frozenset(["prompt", "height", "width"])
    batch_params = frozenset(["prompt"])
    expected_workflow_blocks = IDEOGRAM46_WORKFLOWS
    expected_workflow_defaults = IDEOGRAM46_WORKFLOW_DEFAULTS

    @property
    def pretrained_model_name_or_path(self):
        return tiny_repo()

    def get_pipeline(self, components_manager=None, dtype=torch.float32):
        pipeline = super().get_pipeline(components_manager=components_manager, dtype=dtype)
        # The dummy VAE has a scale factor of 1, unlike the real one (8); match the standard pipeline's processor,
        # which it builds from the VAE, instead of the modular default made for the real model.
        pipeline.update_components(image_processor=VaeImageProcessor(vae_scale_factor=2))
        return pipeline

    def get_dummy_inputs(self, seed=0):
        return {
            "prompt": "a dog is dancing",
            "generator": self.get_generator(seed),
            "num_inference_steps": 2,
            "height": 16,
            "width": 16,
            "output_type": "pt",
        }

    def get_standard_pipeline(self):
        pipe = Ideogram46Pipeline.from_pretrained(self.pretrained_model_name_or_path).to(torch_device)
        pipe.set_progress_bar_config(disable=True)
        return pipe

    def run_both(self, **inputs):
        """Run the standard and the modular pipeline on the same weights and inputs. `reference_images` is given in
        the standard pipeline's form (one list per prompt); a single prompt's list is passed flat to the modular one.
        """
        inputs = {**self.get_dummy_inputs(), "output_type": "np", **inputs}
        inputs = {name: value for name, value in inputs.items() if value is not None}
        expected = self.get_standard_pipeline()(**inputs).images

        references = inputs.get("reference_images")
        if references is not None and len(references) == 1:
            inputs["reference_images"] = references[0]
        inputs["generator"] = self.get_generator(0)
        image = self.get_pipeline().to(torch_device)(**inputs, output="images")
        return np.asarray(image), expected


class TestIdeogram46ModularPipelineFast(Ideogram46ModularPipelineTesterConfig, ModularPipelineTesterMixin):
    def test_matches_standard_pipeline(self):
        image, expected = self.run_both()
        assert image.shape == (1, 16, 16, 3)
        assert np.allclose(image, expected, atol=1e-4)

    def test_matches_standard_pipeline_with_two_prompts(self):
        image, expected = self.run_both(prompt=["a dog", "a cat in a hat"], num_images_per_prompt=2)
        assert image.shape == (4, 16, 16, 3)
        assert np.allclose(image, expected, atol=1e-4)

    def test_matches_standard_pipeline_with_reference_images(self):
        references = [random_image(48, 32, seed=0), random_image(32, 64, seed=1)]
        inputs = {"prompt": "make the dog red", "num_images_per_prompt": 2}
        image, expected = self.run_both(**inputs, reference_images=[references])

        assert image.shape == (2, 16, 16, 3)
        assert np.allclose(image, expected, atol=1e-4)
        _, without_reference = self.run_both(**inputs)
        assert not np.allclose(expected, without_reference, atol=1e-4)

    def test_matches_standard_pipeline_with_reference_images_per_prompt(self):
        first, second = random_image(48, 32, seed=0), random_image(32, 64, seed=1)
        # Each prompt has its own references, with a different number of reference tokens.
        image, expected = self.run_both(
            prompt=["make the dog red", "a cat in a hat"],
            num_images_per_prompt=2,
            reference_images=[[first, second], [second]],
        )
        assert image.shape == (4, 16, 16, 3)
        assert np.allclose(image, expected, atol=1e-4)

    def test_output_size_defaults_to_the_reference_size(self):
        # Off the reference token grid: generated at 68x36 and resized back to 70x37.
        image, expected = self.run_both(reference_images=[[random_image(70, 37)]], height=None, width=None)
        assert image.shape == (1, 37, 70, 3)
        assert np.allclose(image, expected, atol=1e-4)

    def test_workflows_only_take_their_own_inputs(self):
        blocks = self.pipeline_blocks_class()
        text2image = {param.name for param in blocks.get_workflow("text2image").inputs}
        image2image = {param.name for param in blocks.get_workflow("image2image").inputs}

        assert {"reference_images", "output_size", "snapback"}.isdisjoint(text2image)
        assert "reference_images" in image2image
        assert list(blocks.get_workflow("image2image").sub_blocks)[-1] == "snapback"

    def test_edit_needs_reference_images(self):
        pipe = self.get_pipeline().to(torch_device)
        with pytest.raises(ValueError, match="takes a list of images per prompt"):
            pipe(**self.get_dummy_inputs(), reference_images=[], output="images")

    def test_output_size_is_checked(self):
        pipe = self.get_pipeline().to(torch_device)
        inputs = self.get_dummy_inputs()
        with pytest.raises(ValueError, match="The output image is 128x16"):
            pipe(**{**inputs, "height": 16, "width": 128}, output="images")
        with pytest.raises(ValueError, match="must both be divisible by 2"):
            pipe(**{**inputs, "height": 17}, output="images")
        del inputs["width"]
        with pytest.raises(ValueError, match="both `height` and `width`, or neither"):
            pipe(**inputs, output="images")

    def test_min_image_side_is_a_pipeline_config(self):
        pipe = self.get_pipeline().to(torch_device)
        # The tiny checkpoint lowers the minimum below its 16x16 images; the blocks default to the real model's.
        assert pipe.config.min_image_side == 16
        pipe.update_components(min_image_side=32)
        with pytest.raises(ValueError, match="The output image is 16x16"):
            pipe(**self.get_dummy_inputs(), output="images")
        with pytest.raises(ValueError, match="Reference image 0"):
            pipe(**self.get_dummy_inputs(), reference_images=[random_image(16, 16)], output="images")

    def test_sampler_settings_are_pipeline_configs(self):
        pipe = self.get_pipeline().to(torch_device)
        assert (pipe.config.mu, pipe.config.std, pipe.config.alpha) == (1.25, 2.25, 0.25)
        default = pipe(**self.get_dummy_inputs(), output="latents")
        pipe.update_components(alpha=0.5)
        assert not torch.equal(default, pipe(**self.get_dummy_inputs(), output="latents"))

    def test_text_features_are_padded_to_the_longest_prompt(self):
        text_node = Ideogram46TextEncoderStep().init_pipeline(self.pretrained_model_name_or_path)
        text_node.load_components(dtype=torch.float32)
        text_node.to(torch_device)

        short = "a dog"
        long = "a dog is dancing in the rain under a red umbrella"
        features, lengths = text_node(prompt=[short, long], output=["text_features", "text_lengths"]).values()
        assert features.shape[1] == max(lengths) and lengths[0] < lengths[1]
        # Left padding is zeroed, and the padding does not change a prompt's own features.
        assert not features[0, : lengths[1] - lengths[0]].any()
        alone = text_node(prompt=short, output="text_features")
        assert alone.shape[1] == lengths[0]
        assert torch.allclose(features[0, -lengths[0] :], alone[0], atol=1e-5)

        text_node.update_components(max_sequence_length=lengths[0])
        with pytest.raises(ValueError, match=f"exceeds max_sequence_length={lengths[0]}"):
            text_node(prompt=[short, long], output="text_features")

    def test_text_encoder_leaves_the_text_config_unchanged(self):
        pipe = self.get_pipeline().to(torch_device)
        config = pipe.text_encoder.language_model.config
        assert getattr(config, "tie_last_hidden_states", None) is None
        pipe(**self.get_dummy_inputs(), output="images")
        assert getattr(config, "tie_last_hidden_states", None) is None

    @pytest.mark.skipif(
        not (is_peft_available() and is_peft_version(">=", "0.22.0")),
        reason="transformers' `add_adapter` needs peft>=0.22",
    )
    def test_refuses_to_encode_while_a_text_encoder_lora_is_on(self):
        # The magic-prompt LoRA shares the text encoder; it must be off while prompts are encoded for generation.
        from peft import LoraConfig

        pipe = self.get_pipeline().to(torch_device)
        expected = pipe(**self.get_dummy_inputs(), output="images")
        lora = LoraConfig(r=4, target_modules=["q_proj", "v_proj"], init_lora_weights=False)
        pipe.text_encoder.add_adapter(lora, adapter_name="magic_prompt")
        with pytest.raises(ValueError, match="disable_adapters"):
            pipe(**self.get_dummy_inputs(), output="images")
        pipe.text_encoder.disable_adapters()
        assert torch.equal(pipe(**self.get_dummy_inputs(), output="images"), expected)


class Ideogram46ImageConditionedModularPipelineTesterConfig(Ideogram46ModularPipelineTesterConfig):
    params = frozenset(["prompt", "height", "width", "reference_images"])
    batch_params = frozenset(["prompt", "reference_images"])

    def get_dummy_inputs(self, seed=0):
        inputs = super().get_dummy_inputs(seed=seed)
        inputs["reference_images"] = [random_image(48, 32, seed=seed)]
        return inputs


class TestIdeogram46ImageConditionedModularPipelineFast(
    Ideogram46ImageConditionedModularPipelineTesterConfig, ModularPipelineTesterMixin
):
    pass


class TestIdeogram46ModularPipelineLoading(Ideogram46ModularPipelineTesterConfig, ModularLoadingTesterMixin):
    pass


class TestIdeogram46ModularPipelineMemory(Ideogram46ModularPipelineTesterConfig, ModularMemoryTesterMixin):
    pass


class TestIdeogram46ModularPipelineWorkflow(Ideogram46ModularPipelineTesterConfig, ModularWorkflowTesterMixin):
    pass


class TestIdeogram46ModularPipelineLoRA(Ideogram46ModularPipelineTesterConfig, ModularLoraTesterMixin):
    pass


@pytest.mark.skipif(not is_opencv_available(), reason="snapback needs opencv")
class TestIdeogram46ModularPipelineSnapback(Ideogram46ModularPipelineTesterConfig, BaseModularPipelineOutputMixin):
    """The dummy model's output shares nothing with its reference, so these tests stub the VAE decoder to return the
    reference drifted by one level with its top-left corner repainted, at the size being decoded."""

    reference = random_image(64, 32)

    def _fake_decode(self, z, return_dict=False):
        height, width = z.shape[-2:]
        array = np.asarray(self.reference.resize((width, height)), np.float32) + 1
        array[:8, :8] = 250
        image = torch.from_numpy(array.clip(0, 255) / 127.5 - 1).permute(2, 0, 1)
        return (image.unsqueeze(0).repeat(z.shape[0], 1, 1, 1).to(z.device),)

    def get_pipeline(self, components_manager=None, dtype=torch.float32):
        pipeline = super().get_pipeline(components_manager=components_manager, dtype=dtype)
        pipeline.vae.decode = self._fake_decode
        return pipeline

    def get_standard_pipeline(self):
        pipe = super().get_standard_pipeline()
        pipe.vae.decode = self._fake_decode
        return pipe

    def test_matches_standard_pipeline(self):
        inputs = {"prompt": "make the dog red", "num_images_per_prompt": 2, "height": 32, "width": 64}
        image, expected = self.run_both(**inputs, reference_images=[[self.reference]])
        _, raw = self.run_both(**inputs, reference_images=[[self.reference]], snapback=False)
        assert np.allclose(image, expected, atol=1e-4)
        assert not np.allclose(expected, raw, atol=1e-4)

        # Popping the snapback step gives the raw output.
        blocks = self.pipeline_blocks_class()
        blocks.sub_blocks.pop("snapback")
        unsnapped_pipe = blocks.init_pipeline(self.pretrained_model_name_or_path)
        unsnapped_pipe.load_components(dtype=torch.float32)
        unsnapped_pipe.update_components(image_processor=VaeImageProcessor(vae_scale_factor=2))
        unsnapped_pipe.vae.decode = self._fake_decode
        unsnapped_pipe.to(torch_device)
        inputs = {**self.get_dummy_inputs(), **inputs, "output_type": "np"}
        unsnapped = unsnapped_pipe(**inputs, reference_images=[self.reference], output="images")
        assert np.allclose(np.asarray(unsnapped), raw, atol=1e-4)

    def test_matches_standard_pipeline_with_reference_images_per_prompt(self):
        other = random_image(64, 32, seed=1)
        image, expected = self.run_both(
            prompt=["make the dog red", "a cat"],
            num_images_per_prompt=2,
            reference_images=[[self.reference], [other]],
            height=32,
            width=64,
        )
        assert np.allclose(image, expected, atol=1e-4)

    def test_snapback_step_runs_standalone(self):
        pipe = self.get_standard_pipeline()
        inputs = {**self.get_dummy_inputs(), "height": 32, "width": 64, "output_type": "pil", "snapback": False}
        raw = pipe(**inputs, reference_images=[[self.reference]]).images[0]

        snapback = Ideogram46SnapbackStep().init_pipeline()
        snapback.update_components(image_processor=pipe.image_processor)
        snapped = snapback(images=[raw], reference_images=[self.reference], output="images")[0]

        assert snapped.tobytes() == diff_snapback(raw, self.reference).tobytes()
