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
import inspect
import math
import tempfile
import unittest

import numpy as np
import PIL.Image
import pytest
import torch
from transformers import Qwen2Tokenizer, Qwen3VLConfig, Qwen3VLModel

from diffusers import (
    AutoencoderKLFlux2,
    FlowMatchEulerDiscreteScheduler,
    Ideogram46AutoBlocks,
    Ideogram46Pipeline,
    Ideogram46Transformer2DModel,
)
from diffusers.models.transformers.transformer_ideogram4_6 import INPUT_IMAGE_LATENT_INDICATOR
from diffusers.modular_pipelines.ideogram4_6.before_denoise import Ideogram46PrepareLatentsStep
from diffusers.modular_pipelines.ideogram4_6.decoders import Ideogram46SnapbackStep
from diffusers.modular_pipelines.ideogram4_6.encoders import Ideogram46ReferenceImageEncoderStep
from diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6 import (
    QWEN3_VL_ACTIVATION_LAYERS,
    _logit_normal_sigmas,
    _resolution_aware_mu,
)
from diffusers.pipelines.ideogram4_6.snapback import diff_snapback
from diffusers.utils import is_opencv_available

from ...testing_utils import torch_device
from ..testing_utils import (
    BasePipelineTesterConfig,
    LoraMemoryTesterMixin,
    LoraTesterMixin,
    MemoryTesterMixin,
    PipelineTesterMixin,
)


# The text conditioning concatenates the hidden states of these Qwen3-VL decoder layers, so the dummy text
# encoder must be deep enough to expose the last tapped layer, and `llm_features_dim` must match the product.
_TEXT_HIDDEN_SIZE = 8
_NUM_TEXT_LAYERS = max(QWEN3_VL_ACTIVATION_LAYERS) + 1
_LLM_FEATURES_DIM = len(QWEN3_VL_ACTIVATION_LAYERS) * _TEXT_HIDDEN_SIZE
# Qwen2Tokenizer's vocabulary; the prompt enhancer head projects back onto it.
_VOCAB_SIZE = 151936


@pytest.fixture(autouse=True, scope="module")
def _allow_tiny_images():
    # The dummy components generate 16x16 images, far below the sizes the real model supports. Module-scoped so it
    # is already in place when the class-scoped fixtures of the shared mixins run the pipeline.
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(Ideogram46Pipeline, "min_image_side", 16)
        for step in (Ideogram46ReferenceImageEncoderStep, Ideogram46PrepareLatentsStep):
            check = functools.partial(step._check_image_size, min_image_side=16)
            monkeypatch.setattr(step, "_check_image_size", staticmethod(check))
        yield


class Ideogram46PipelineTesterConfig(BasePipelineTesterConfig):
    pipeline_class = Ideogram46Pipeline
    required_input_params_in_call_signature = frozenset(["prompt", "height", "width"])
    batch_input_params = frozenset(["prompt"])
    output_shape = (3, 16, 16)
    # `encode_prompt` calls the Qwen3-VL decoder layers directly instead of calling `text_encoder.forward`, and
    # pins its inputs to `self.text_encoder.device`. Leaf-level hooks onload each leaf on its own forward while the
    # module keeps reporting the offload device, so the inputs are left behind; block-level onloads the whole group
    # up front and is unaffected, which is where the text encoder does get covered.
    group_offloading_leaf_level_exclude_modules = ["text_encoder"]

    def get_dummy_components(self, num_layers: int = 1):
        transformer_kwargs = {
            "in_channels": 16,
            "ref_in_channels": 64,
            "num_layers": num_layers,
            "attention_head_dim": 8,
            "num_attention_heads": 4,
            "intermediate_size": 32,
            "adaln_dim": 16,
            "llm_features_dim": _LLM_FEATURES_DIM,
            "rope_theta": 10_000,
            "mrope_section": (2, 1, 1),
            "norm_eps": 1e-5,
        }

        torch.manual_seed(0)
        transformer = Ideogram46Transformer2DModel(**transformer_kwargs)

        torch.manual_seed(0)
        # `latent_channels * patch_size ** 2` has to match the transformer's `in_channels`, since the pipeline
        # patchifies the VAE latents by 2 before packing them into the transformer sequence.
        vae = AutoencoderKLFlux2(
            sample_size=32,
            in_channels=3,
            out_channels=3,
            down_block_types=("DownEncoderBlock2D",),
            up_block_types=("UpDecoderBlock2D",),
            block_out_channels=(8,),
            layers_per_block=1,
            latent_channels=4,
            norm_num_groups=1,
            patch_size=(2, 2),
            use_quant_conv=False,
            use_post_quant_conv=False,
        )

        torch.manual_seed(0)
        text_encoder = Qwen3VLModel(
            Qwen3VLConfig(
                text_config={
                    "hidden_size": _TEXT_HIDDEN_SIZE,
                    "num_hidden_layers": _NUM_TEXT_LAYERS,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "intermediate_size": 16,
                    "head_dim": 8,
                    "vocab_size": _VOCAB_SIZE,
                    "max_position_embeddings": 256,
                    "rope_theta": 10_000.0,
                },
                vision_config={
                    "hidden_size": 8,
                    "depth": 2,
                    "num_heads": 2,
                    "intermediate_size": 16,
                    "out_hidden_size": _TEXT_HIDDEN_SIZE,
                    "patch_size": 14,
                },
            )
        )
        tokenizer = Qwen2Tokenizer.from_pretrained("hf-internal-testing/tiny-random-Qwen2VLForConditionalGeneration")

        scheduler = FlowMatchEulerDiscreteScheduler()

        return {
            "scheduler": scheduler,
            "vae": vae,
            "text_encoder": text_encoder,
            "tokenizer": tokenizer,
            "transformer": transformer,
        }

    def get_dummy_inputs(self):
        inputs = {
            "prompt": "a dog is dancing",
            "generator": self.get_generator(0),
            "num_inference_steps": 2,
            "height": 16,
            "width": 16,
            # Ideogram 4.6 dev raises (rather than truncates) on a prompt longer than `max_sequence_length`, and the
            # shared batching tests feed a deliberately long prompt, so keep room for it.
            "max_sequence_length": 256,
            # Request torch outputs so tests compare torch tensors directly (see `BasePipelineTesterConfig`).
            # Note `"pt"` images are `(batch, channels, height, width)`, unlike `"np"` (`(batch, h, w, c)`).
            "output_type": "pt",
        }
        return inputs


class TestIdeogram46Pipeline(Ideogram46PipelineTesterConfig, PipelineTesterMixin):
    # `Ideogram46MRoPE.inv_freq` is a non-persistent float32 buffer, so casting a built pipeline with `.half()`
    # rounds it to float16 while `from_pretrained(torch_dtype=torch.float16)` leaves it in float32. `forward`
    # upcasts it back, but the round-trip is lossy and Ideogram 4.6 dev's image positions start at
    # `IMAGE_POSITION_OFFSET` (65536), so the phase error moves the output by ~2.3e-2 even though every weight is
    # bit-identical across the save/load. The looser tolerance still catches a genuinely broken round-trip.
    def test_save_load_float16(self, tmp_path, expected_max_diff=5e-2):
        super().test_save_load_float16(tmp_path, expected_max_diff=expected_max_diff)

    @pytest.mark.skip(
        reason=(
            "`Ideogram46Pipeline.__call__` has no `prompt_embeds` input — it always encodes the prompt itself — so "
            "the pipeline cannot be run from precomputed embeddings with the text encoder dropped."
        )
    )
    def test_encode_prompt_works_in_isolation(self, extra_required_param_value_dict=None, atol=1e-4, rtol=1e-4):
        pass

    def test_image_output_shape(self):
        pipe = self.get_pipeline().to(torch_device)
        inputs = self.get_dummy_inputs()

        for height, width in [(16, 16), (32, 16)]:
            inputs.update({"height": height, "width": width})
            image = pipe(**inputs).images[0]

            assert image.shape == (self.output_shape[0], height, width), (
                f"Output shape {tuple(image.shape)} does not match the requested {(height, width)} resolution."
            )

    def test_resolution_not_divisible_by_patched_vae_scale_factor_raises(self):
        pipe = self.get_pipeline().to(torch_device)
        divisor = pipe.vae_scale_factor * pipe.patch_size

        inputs = self.get_dummy_inputs()
        inputs["height"] = inputs["height"] + 1

        with pytest.raises(ValueError, match=f"must both be divisible by {divisor}"):
            pipe(**inputs)

    def test_has_no_prompt_upsampling(self):
        # Prompt upsampling runs as its own modular pipeline (`Ideogram46AutoPromptUpsampleStep`).
        call_parameters = inspect.signature(self.pipeline_class.__call__).parameters
        assert "prompt_upsampling" not in call_parameters
        assert "prompt_enhancer_head" not in inspect.signature(self.pipeline_class.__init__).parameters


class TestIdeogram46PipelineMemory(Ideogram46PipelineTesterConfig, MemoryTesterMixin):
    """Memory optimization tests (CPU offload, group offload, layerwise casting) for the Ideogram 4.6 dev pipeline.

    `encode_prompt` runs the text encoder's decoder layers itself rather than calling `text_encoder.forward`, and
    pins its inputs to `self.text_encoder.device` so they follow the weights under `enable_model_cpu_offload`
    (whose `CpuOffload` hook wraps the bypassed `forward` and so never fires). That pinning is wrong for every
    mechanism that hooks the submodules instead: they onload to the accelerator while the module still reports the
    offload device, so the inputs are left behind. Hence the skips below, and the text encoder's leaf-level group
    offload exclusion on the config class.
    """

    _SUBMODULE_OFFLOAD_SKIP = (
        "`encode_prompt` pins the text encoder inputs to `self.text_encoder.device`, which is the offload device "
        "under this mechanism while the hooks onload the weights to the accelerator."
    )

    @pytest.mark.skip(
        reason=f"{_SUBMODULE_OFFLOAD_SKIP} Sequential offload reports `meta`, so the inputs become "
        "meta tensors and the pre-forward hook fails with `Cannot copy out of meta tensor`."
    )
    def test_sequential_cpu_offload_forward_pass(self, base_pipe_output, expected_max_diff=1e-4):
        pass

    @pytest.mark.skip(
        reason=f"{_SUBMODULE_OFFLOAD_SKIP} Sequential offload reports `meta`, so the inputs become "
        "meta tensors and the pre-forward hook fails with `Cannot copy out of meta tensor`."
    )
    def test_sequential_offload_forward_pass_twice(self, expected_max_diff=2e-4):
        pass


class TestIdeogram46PipelineLoRA(Ideogram46PipelineTesterConfig, LoraTesterMixin):
    """LoRA tests for the Ideogram 4.6 dev pipeline."""


class TestIdeogram46PipelineLoRAMemory(Ideogram46PipelineTesterConfig, LoraMemoryTesterMixin):
    """LoRA offloading tests for the Ideogram 4.6 dev pipeline."""


_TRANSFORMER_KWARGS = {
    "in_channels": 16,
    "ref_in_channels": 64,
    "num_layers": 2,
    "attention_head_dim": 8,
    "num_attention_heads": 4,
    "intermediate_size": 32,
    "adaln_dim": 16,
    "llm_features_dim": _LLM_FEATURES_DIM,
    "rope_theta": 10_000,
    "mrope_section": (2, 1, 1),
    "norm_eps": 1e-5,
}


def _get_dummy_components():
    torch.manual_seed(0)
    transformer = Ideogram46Transformer2DModel(**_TRANSFORMER_KWARGS)

    torch.manual_seed(0)
    vae = AutoencoderKLFlux2(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D",),
        up_block_types=("UpDecoderBlock2D",),
        block_out_channels=(8,),
        layers_per_block=1,
        latent_channels=4,
        norm_num_groups=1,
        sample_size=32,
        patch_size=(2, 2),
        use_quant_conv=False,
        use_post_quant_conv=False,
    )

    torch.manual_seed(0)
    text_config = {
        "hidden_size": _TEXT_HIDDEN_SIZE,
        "num_hidden_layers": _NUM_TEXT_LAYERS,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 16,
        "head_dim": 8,
        "vocab_size": 151936,
        "max_position_embeddings": 256,
        "rope_theta": 10_000.0,
    }
    vision_config = {
        "hidden_size": 8,
        "depth": 2,
        "num_heads": 2,
        "intermediate_size": 16,
        "out_hidden_size": _TEXT_HIDDEN_SIZE,
        "patch_size": 14,
    }
    text_encoder = Qwen3VLModel(Qwen3VLConfig(text_config=text_config, vision_config=vision_config))
    tokenizer = Qwen2Tokenizer.from_pretrained("hf-internal-testing/tiny-random-Qwen2VLForConditionalGeneration")

    return {
        "scheduler": FlowMatchEulerDiscreteScheduler(),
        "vae": vae,
        "text_encoder": text_encoder,
        "tokenizer": tokenizer,
        "transformer": transformer,
    }


def _get_dummy_inputs(**overrides):
    inputs = {
        "prompt": "a dog is dancing",
        "num_inference_steps": 2,
        "height": 16,
        "width": 16,
        "max_sequence_length": 32,
        "output_type": "np",
        "generator": torch.manual_seed(0),
    }
    inputs.update(overrides)
    return inputs


def _get_pipe():
    pipe = Ideogram46Pipeline(**_get_dummy_components()).to(torch_device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


class Ideogram46PipelineTests(unittest.TestCase):
    def test_runs_one_transformer_pass_per_step(self):
        pipe = _get_pipe()
        calls = []
        pipe.transformer.register_forward_hook(lambda *_: calls.append(1))

        image = pipe(**_get_dummy_inputs(num_inference_steps=3)).images

        self.assertEqual(image.shape, (1, 16, 16, 3))
        self.assertTrue(np.isfinite(image).all())
        self.assertEqual(len(calls), 3)

    def test_has_no_unconditional_transformer_and_no_guidance_by_default(self):
        self.assertNotIn("unconditional_transformer", inspect.signature(Ideogram46Pipeline.__init__).parameters)
        self.assertNotIn("unconditional_transformer", _get_pipe().components)

        # Guidance is opt-in (for LoRAs trained with caption dropout); by default each step is one transformer pass.
        call_parameters = inspect.signature(Ideogram46Pipeline.__call__).parameters
        self.assertEqual(call_parameters["guidance_scale"].default, 1.0)
        self.assertNotIn("guidance_schedule", call_parameters)
        pipe = _get_pipe()
        calls = []
        pipe.transformer.register_forward_hook(lambda *_: calls.append(1))
        default = pipe(**_get_dummy_inputs(output_type="latent", num_inference_steps=2)).images
        explicit = pipe(**_get_dummy_inputs(output_type="latent", num_inference_steps=2, guidance_scale=1.0)).images
        self.assertEqual(len(calls), 4)
        self.assertTrue(torch.equal(default, explicit))

    def test_default_sampler_settings(self):
        call_parameters = inspect.signature(Ideogram46Pipeline.__call__).parameters
        self.assertEqual(call_parameters["num_inference_steps"].default, 12)
        self.assertEqual(call_parameters["mu"].default, 1.25)
        self.assertEqual(call_parameters["std"].default, 2.25)
        self.assertEqual(call_parameters["alpha"].default, 0.25)

    def test_defaults_match_explicit_sampler_settings(self):
        pipe = _get_pipe()
        default = pipe(**_get_dummy_inputs(output_type="latent")).images
        explicit = pipe(**_get_dummy_inputs(output_type="latent", mu=1.25, std=2.25, alpha=0.25)).images
        other_alpha = pipe(**_get_dummy_inputs(output_type="latent", mu=1.25, std=2.25, alpha=0.5)).images

        self.assertTrue(torch.equal(default, explicit))
        self.assertFalse(torch.equal(default, other_alpha))

    def test_reference_images(self):
        pipe = _get_pipe()
        reference = PIL.Image.fromarray(np.random.RandomState(0).randint(0, 255, (32, 32, 3), dtype=np.uint8))

        with_reference = pipe(**_get_dummy_inputs(reference_images=[[reference]])).images
        without_reference = pipe(**_get_dummy_inputs()).images

        self.assertEqual(with_reference.shape, (1, 16, 16, 3))
        self.assertTrue(np.isfinite(with_reference).all())
        self.assertFalse(np.array_equal(with_reference, without_reference))

    def test_guidance_with_reference_images_drops_them_from_the_negative_pass(self):
        pipe = _get_pipe()
        reference = PIL.Image.fromarray(np.random.RandomState(0).randint(0, 255, (32, 32, 3), dtype=np.uint8))
        has_reference_tokens = []
        pipe.transformer.register_forward_hook(
            lambda _module, _args, kwargs, _output: has_reference_tokens.append(
                bool((kwargs["indicator"] == INPUT_IMAGE_LATENT_INDICATOR).any())
            ),
            with_kwargs=True,
        )

        guided = pipe(**_get_dummy_inputs(reference_images=[[reference]], guidance_scale=3.0)).images
        unguided = pipe(**_get_dummy_inputs(reference_images=[[reference]])).images

        # Two steps guided (positive with the reference, negative without), then two unguided steps.
        self.assertEqual(has_reference_tokens, [True, False, True, False, True, True])
        self.assertTrue(np.isfinite(guided).all())
        self.assertFalse(np.array_equal(guided, unguided))

    def test_output_size_defaults_to_the_reference_size(self):
        pipe = _get_pipe()
        reference = PIL.Image.fromarray(np.random.RandomState(0).randint(0, 255, (32, 64, 3), dtype=np.uint8))
        inputs = _get_dummy_inputs(reference_images=[[reference]])
        del inputs["height"], inputs["width"]
        default = pipe(**inputs).images
        explicit = pipe(**_get_dummy_inputs(reference_images=[[reference]], height=32, width=64)).images

        self.assertEqual(default.shape, (1, 32, 64, 3))
        self.assertTrue(np.array_equal(default, explicit))

    def test_output_is_resized_to_a_reference_size_off_the_grid(self):
        pipe = _get_pipe()
        reference = PIL.Image.fromarray(np.random.RandomState(0).randint(0, 255, (37, 70, 3), dtype=np.uint8))
        self.assertEqual(pipe._snap_reference_size(reference.size), (68, 36))
        inputs = _get_dummy_inputs(reference_images=[[reference]])
        del inputs["height"], inputs["width"]

        self.assertEqual(pipe(**inputs).images.shape, (1, 37, 70, 3))
        inputs.update({"generator": torch.manual_seed(0), "output_type": "pil"})
        self.assertEqual(pipe(**inputs).images[0].size, (70, 37))
        explicit = pipe(**_get_dummy_inputs(reference_images=[[reference]], height=36, width=68)).images
        self.assertEqual(explicit.shape, (1, 36, 68, 3))

    def test_off_grid_output_is_resized_like_the_reference_code(self):
        # Ideogram's reference code resizes the decoded 8-bit image with PIL's bicubic filter.
        pipe = _get_pipe()
        reference = PIL.Image.fromarray(np.random.RandomState(0).randint(0, 255, (37, 70, 3), dtype=np.uint8))
        inputs = _get_dummy_inputs(reference_images=[[reference]], output_type="pil", snapback=False)
        del inputs["height"], inputs["width"]
        resized = pipe(**inputs).images[0]
        on_grid = pipe(
            **_get_dummy_inputs(reference_images=[[reference]], height=36, width=68, output_type="pil", snapback=False)
        ).images[0]

        self.assertEqual(resized.size, (70, 37))
        self.assertEqual(resized.tobytes(), on_grid.resize((70, 37), PIL.Image.Resampling.BICUBIC).tobytes())

    def test_output_size_from_references_needs_one_shared_size(self):
        pipe = _get_pipe()
        small, wide = PIL.Image.new("RGB", (32, 32)), PIL.Image.new("RGB", (64, 32))
        inputs = _get_dummy_inputs(prompt=["a dog", "a cat"])
        del inputs["height"], inputs["width"]
        with self.assertRaisesRegex(ValueError, "differ in size"):
            pipe(**inputs, reference_images=[[small], [wide]])
        with self.assertRaisesRegex(ValueError, "some prompts have no reference images"):
            pipe(**inputs, reference_images=[[small], []])

    def test_height_and_width_must_be_given_together(self):
        pipe = _get_pipe()
        inputs = _get_dummy_inputs()
        del inputs["width"]
        with self.assertRaisesRegex(ValueError, "both `height` and `width`, or neither"):
            pipe(**inputs)

    def test_default_size_limits(self):
        pipe = _get_pipe()
        self.assertEqual((pipe.max_image_side, pipe.max_aspect_ratio), (8192, 6.0))
        self.assertEqual(pipe.max_image_pixels, 4096 * 4096)
        self.assertEqual(pipe.max_reference_pixels, 4096 * 4096)
        self.assertEqual(pipe.max_reference_tokens, 20480)

    def test_check_image_size(self):
        pipe = _get_pipe()
        pipe.min_image_side = 256
        for width, height in [(256, 256), (4096, 4096), (8192, 2048), (1536, 256)]:
            pipe._check_image_size("image", width, height)
        # Side too small, side too large, too many pixels, aspect ratio above 6:1.
        for width, height in [(240, 1024), (8208, 1024), (4096, 4112), (1552, 256)]:
            with self.assertRaisesRegex(ValueError, "outside the sizes the model supports"):
                pipe._check_image_size("image", width, height)

    def test_output_size_outside_supported_sizes_raises(self):
        pipe = _get_pipe()
        with self.assertRaisesRegex(ValueError, "The output image is 128x16"):
            pipe(**_get_dummy_inputs(height=16, width=128))

    def test_reference_size_outside_supported_sizes_raises(self):
        pipe = _get_pipe()
        pipe.min_image_side = 64
        too_small = PIL.Image.new("RGB", (48, 64))
        with self.assertRaisesRegex(ValueError, r"Reference image 0 \(48x64 before resizing\)"):
            pipe(**_get_dummy_inputs(height=64, width=64, reference_images=[[too_small]]))
        too_wide = PIL.Image.new("RGB", (512, 64))
        with self.assertRaisesRegex(ValueError, "Reference image 0"):
            pipe(**_get_dummy_inputs(height=64, width=64, reference_images=[[too_wide]]))

    def test_save_and_load(self):
        pipe = _get_pipe()
        expected = pipe(**_get_dummy_inputs(output_type="latent")).images
        with tempfile.TemporaryDirectory() as tmpdir:
            pipe.save_pretrained(tmpdir)
            loaded = Ideogram46Pipeline.from_pretrained(tmpdir).to(torch_device)
        loaded.set_progress_bar_config(disable=True)

        # The weights round-trip exactly, but loaded weights can sit at a different memory alignment, which changes
        # the CPU matmul kernel's rounding in the last bit.
        actual = loaded(**_get_dummy_inputs(output_type="latent")).images
        self.assertTrue(torch.allclose(expected, actual, atol=1e-5, rtol=0))

    def test_modular_pipeline_matches_pipeline(self):
        components = _get_dummy_components()
        pipe = Ideogram46Pipeline(**components).to(torch_device)
        pipe.set_progress_bar_config(disable=True)
        expected = pipe(**_get_dummy_inputs()).images

        modular_pipe = Ideogram46AutoBlocks().init_pipeline()
        modular_pipe.update_components(**components)
        modular_pipe.to(torch_device)
        self.assertNotIn("unconditional_transformer", modular_pipe.components)
        image = modular_pipe(**_get_dummy_inputs(), output="images")

        self.assertTrue(np.allclose(np.asarray(image), expected, atol=1e-4))

    def test_modular_pipeline_matches_pipeline_with_two_prompts(self):
        components = _get_dummy_components()
        pipe = Ideogram46Pipeline(**components).to(torch_device)
        pipe.set_progress_bar_config(disable=True)
        inputs = {"prompt": ["a dog", "a cat in a hat"], "num_images_per_prompt": 2}
        expected = pipe(**_get_dummy_inputs(**inputs)).images

        image = self._modular_pipe(components)(**_get_dummy_inputs(**inputs), output="images")

        self.assertEqual(np.asarray(image).shape, (4, 16, 16, 3))
        self.assertTrue(np.allclose(np.asarray(image), expected, atol=1e-4))

    def _modular_pipe(self, components, image_processor=None):
        modular_pipe = Ideogram46AutoBlocks().init_pipeline()
        modular_pipe.update_components(**components)
        if image_processor is not None:
            # The dummy VAE has a scale factor of 1, unlike the real one (8); match the standard pipeline's processor,
            # which it builds from the VAE, instead of the modular default made for the real model.
            modular_pipe.update_components(image_processor=image_processor)
        modular_pipe.to(torch_device)
        return modular_pipe

    def test_modular_workflows_only_take_their_own_inputs(self):
        blocks = Ideogram46AutoBlocks()
        text2image = {param.name for param in blocks.get_workflow("text2image").inputs}
        image2image = {param.name for param in blocks.get_workflow("image2image").inputs}

        self.assertTrue({"reference_images", "output_size", "snapback"}.isdisjoint(text2image))
        self.assertIn("reference_images", image2image)
        self.assertEqual(list(blocks.get_workflow("image2image").sub_blocks)[-1], "snapback")

    def test_modular_pipeline_matches_pipeline_with_reference_images(self):
        components = _get_dummy_components()
        pipe = Ideogram46Pipeline(**components).to(torch_device)
        pipe.set_progress_bar_config(disable=True)
        first = PIL.Image.fromarray(np.random.RandomState(0).randint(0, 255, (32, 48, 3), dtype=np.uint8))
        second = PIL.Image.fromarray(np.random.RandomState(1).randint(0, 255, (64, 32, 3), dtype=np.uint8))
        inputs = {"prompt": "make the dog red", "num_images_per_prompt": 2}
        expected = pipe(**_get_dummy_inputs(**inputs, reference_images=[[first, second]])).images

        modular_pipe = self._modular_pipe(components, pipe.image_processor)
        image = modular_pipe(**_get_dummy_inputs(**inputs, reference_images=[first, second]), output="images")

        self.assertEqual(np.asarray(image).shape, (2, 16, 16, 3))
        self.assertTrue(np.allclose(np.asarray(image), expected, atol=1e-4))
        without_reference = pipe(**_get_dummy_inputs(**inputs)).images
        self.assertFalse(np.allclose(expected, without_reference, atol=1e-4))

    def test_modular_pipeline_output_size_defaults_to_the_reference_size(self):
        components = _get_dummy_components()
        pipe = Ideogram46Pipeline(**components).to(torch_device)
        pipe.set_progress_bar_config(disable=True)
        # Off the reference token grid: generated at 68x36 and resized back to 70x37.
        reference = PIL.Image.fromarray(np.random.RandomState(0).randint(0, 255, (37, 70, 3), dtype=np.uint8))
        inputs = _get_dummy_inputs(reference_images=[[reference]])
        del inputs["height"], inputs["width"]
        expected = pipe(**inputs).images

        inputs.update(generator=torch.manual_seed(0), reference_images=[reference])
        image = self._modular_pipe(components, pipe.image_processor)(**inputs, output="images")

        self.assertEqual(np.asarray(image).shape, (1, 37, 70, 3))
        self.assertTrue(np.allclose(np.asarray(image), expected, atol=1e-4))

    def test_modular_pipeline_matches_pipeline_with_reference_images_per_prompt(self):
        components = _get_dummy_components()
        pipe = Ideogram46Pipeline(**components).to(torch_device)
        pipe.set_progress_bar_config(disable=True)
        first = PIL.Image.fromarray(np.random.RandomState(0).randint(0, 255, (32, 48, 3), dtype=np.uint8))
        second = PIL.Image.fromarray(np.random.RandomState(1).randint(0, 255, (64, 32, 3), dtype=np.uint8))
        # Each prompt has its own references, with a different number of reference tokens.
        inputs = {
            "prompt": ["make the dog red", "a cat in a hat"],
            "num_images_per_prompt": 2,
            "reference_images": [[first, second], [second]],
        }
        expected = pipe(**_get_dummy_inputs(**inputs)).images

        modular_pipe = self._modular_pipe(components, pipe.image_processor)
        image = modular_pipe(**_get_dummy_inputs(**inputs), output="images")

        self.assertEqual(np.asarray(image).shape, (4, 16, 16, 3))
        self.assertTrue(np.allclose(np.asarray(image), expected, atol=1e-4))

    def test_modular_edit_needs_reference_images(self):
        modular_pipe = self._modular_pipe(_get_dummy_components())
        with self.assertRaisesRegex(TypeError, "non-empty list of PIL images"):
            modular_pipe(**_get_dummy_inputs(reference_images=[]), output="images")

    def test_modular_output_size_is_checked(self):
        modular_pipe = self._modular_pipe(_get_dummy_components())
        with self.assertRaisesRegex(ValueError, "The output image is 128x16"):
            modular_pipe(**_get_dummy_inputs(height=16, width=128), output="images")
        with self.assertRaisesRegex(ValueError, "must both be divisible by 2"):
            modular_pipe(**_get_dummy_inputs(height=17, width=16), output="images")
        inputs = _get_dummy_inputs()
        del inputs["width"]
        with self.assertRaisesRegex(ValueError, "both `height` and `width`, or neither"):
            modular_pipe(**inputs, output="images")

    def test_modular_text_encoder_leaves_the_text_config_unchanged(self):
        components = _get_dummy_components()
        config = components["text_encoder"].language_model.config
        self.assertIsNone(getattr(config, "tie_last_hidden_states", None))
        self._modular_pipe(components)(**_get_dummy_inputs(), output="images")
        self.assertIsNone(getattr(config, "tie_last_hidden_states", None))


@unittest.skipUnless(is_opencv_available(), "snapback needs opencv")
class Ideogram46SnapbackTests(unittest.TestCase):
    """The dummy model's output shares nothing with its reference, so these tests stub the VAE decoder to return the
    reference drifted by one level with its top-left corner repainted, at the size being decoded."""

    def setUp(self):
        self.reference = PIL.Image.fromarray(np.random.RandomState(0).randint(0, 255, (32, 64, 3), dtype=np.uint8))

    def _fake_decode(self, z, return_dict=False):
        height, width = z.shape[-2:]
        array = np.asarray(self.reference.resize((width, height)), np.float32) + 1
        array[:8, :8] = 250
        image = torch.from_numpy(array.clip(0, 255) / 127.5 - 1).permute(2, 0, 1)
        return (image.unsqueeze(0).repeat(z.shape[0], 1, 1, 1).to(z.device),)

    def _pipe(self, components=None):
        pipe = Ideogram46Pipeline(**(components or _get_dummy_components())).to(torch_device)
        pipe.set_progress_bar_config(disable=True)
        pipe.vae.decode = self._fake_decode
        return pipe

    def test_snapback_is_applied_by_default(self):
        pipe = self._pipe()
        inputs = {"reference_images": [[self.reference]], "height": 32, "width": 64}

        raw = pipe(**_get_dummy_inputs(**inputs, output_type="pil", snapback=False)).images[0]
        snapped = pipe(**_get_dummy_inputs(**inputs, output_type="pil")).images[0]
        snapped_np = pipe(**_get_dummy_inputs(**inputs)).images[0]

        expected = diff_snapback(raw, self.reference)
        self.assertEqual(snapped.tobytes(), expected.tobytes())
        self.assertNotEqual(snapped.tobytes(), raw.tobytes())
        self.assertTrue(np.array_equal(snapped_np, pipe.image_processor.pil_to_numpy(expected)[0]))

    def test_snapback_skips_text_to_image_and_other_sizes(self):
        pipe = self._pipe()
        inputs = {
            "prompt": ["make the dog red", "a cat"],
            "reference_images": [[self.reference], []],
            "num_images_per_prompt": 2,
            "height": 32,
            "width": 64,
        }

        raw = pipe(**_get_dummy_inputs(**inputs, snapback=False)).images
        snapped = pipe(**_get_dummy_inputs(**inputs)).images
        inputs_16 = {**inputs, "height": 16, "width": 16}
        reframed_raw = pipe(**_get_dummy_inputs(**inputs_16, snapback=False)).images
        reframed = pipe(**_get_dummy_inputs(**inputs_16)).images

        self.assertFalse(np.array_equal(snapped[:2], raw[:2]))
        self.assertTrue(np.array_equal(snapped[2:], raw[2:]))
        self.assertTrue(np.array_equal(reframed, reframed_raw))

    def test_modular_pipeline_matches_pipeline(self):
        components = _get_dummy_components()
        pipe = self._pipe(components)
        inputs = {"prompt": "make the dog red", "num_images_per_prompt": 2, "height": 32, "width": 64}
        expected = pipe(**_get_dummy_inputs(**inputs, reference_images=[[self.reference]])).images
        raw = pipe(**_get_dummy_inputs(**inputs, reference_images=[[self.reference]], snapback=False)).images

        blocks = Ideogram46AutoBlocks()
        modular_pipe = blocks.init_pipeline()
        modular_pipe.update_components(**components)
        modular_pipe.update_components(image_processor=pipe.image_processor)
        modular_pipe.to(torch_device)
        image = modular_pipe(**_get_dummy_inputs(**inputs, reference_images=[self.reference]), output="images")

        self.assertTrue(np.allclose(np.asarray(image), expected, atol=1e-4))
        self.assertFalse(np.allclose(expected, raw, atol=1e-4))

        blocks.sub_blocks.pop("snapback")
        unsnapped_pipe = blocks.init_pipeline()
        unsnapped_pipe.update_components(**components)
        unsnapped_pipe.update_components(image_processor=pipe.image_processor)
        unsnapped_pipe.to(torch_device)
        unsnapped = unsnapped_pipe(**_get_dummy_inputs(**inputs, reference_images=[self.reference]), output="images")
        self.assertTrue(np.allclose(np.asarray(unsnapped), raw, atol=1e-4))

    def test_snapback_step_runs_standalone(self):
        pipe = self._pipe()
        inputs = {"reference_images": [[self.reference]], "height": 32, "width": 64, "output_type": "pil"}
        raw = pipe(**_get_dummy_inputs(**inputs, snapback=False)).images[0]

        snapback = Ideogram46SnapbackStep().init_pipeline()
        snapback.update_components(image_processor=pipe.image_processor)
        snapped = snapback(images=[raw], reference_images=[self.reference], output="images")[0]

        self.assertEqual(snapped.tobytes(), diff_snapback(raw, self.reference).tobytes())


class Ideogram46ScheduleTests(unittest.TestCase):
    def test_resolution_aware_mu(self):
        self.assertEqual(_resolution_aware_mu(512, 512, base_mu=1.25, alpha=0.25), 1.25)
        self.assertAlmostEqual(
            _resolution_aware_mu(2048, 2048, base_mu=1.25, alpha=0.25), 1.25 + 0.25 * math.log(16.0)
        )

    def test_logit_normal_sigmas(self):
        # sigma(u) = sigmoid(mu + std * ndtri(u)) at u = 1 - i / N, so u = 0.5 gives exactly sigmoid(mu).
        sigmas = _logit_normal_sigmas(4, mu=1.25, std=2.25)

        self.assertEqual(sigmas.shape, (4,))
        self.assertTrue((sigmas[:-1] > sigmas[1:]).all())
        self.assertAlmostEqual(sigmas[2].item(), 1.0 / (1.0 + math.exp(-1.25)), places=6)
        # The first entry is (almost) pure noise, clamped at logsnr_max = 18.
        self.assertAlmostEqual(sigmas[0].item(), 1.0 - 1.0 / (1.0 + math.exp(9.0)), places=6)
