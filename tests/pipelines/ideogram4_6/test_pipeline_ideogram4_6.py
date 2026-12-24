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

import inspect
import math

import numpy as np
import PIL.Image
import pytest
import torch
from transformers import Qwen2Tokenizer, Qwen3VLConfig, Qwen3VLModel

from diffusers import (
    AutoencoderKLFlux2,
    FlowMatchEulerDiscreteScheduler,
    Ideogram46Pipeline,
    Ideogram46Transformer2DModel,
)
from diffusers.models.transformers.transformer_ideogram4_6 import INPUT_IMAGE_LATENT_INDICATOR
from diffusers.pipelines.ideogram4_6 import pipeline_ideogram4_6
from diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6 import (
    QWEN3_VL_ACTIVATION_LAYERS,
    _logit_normal_sigmas,
    _resolution_aware_mu,
)
from diffusers.pipelines.ideogram4_6.snapback import diff_snapback
from diffusers.utils import is_opencv_available, is_peft_available, is_peft_version

from ...testing_utils import torch_device
from ..testing_utils import (
    BasePipelineTesterConfig,
    LoraMemoryTesterMixin,
    LoraTesterMixin,
    MemoryTesterMixin,
    PipelineTesterMixin,
)
from ..testing_utils.common import BasePipelineOutputMixin


# The text conditioning concatenates the hidden states of these Qwen3-VL decoder layers, so the dummy text
# encoder must be deep enough to expose the last tapped layer, and `llm_features_dim` must match the product.
_TEXT_HIDDEN_SIZE = 8
_NUM_TEXT_LAYERS = max(QWEN3_VL_ACTIVATION_LAYERS) + 1
_LLM_FEATURES_DIM = len(QWEN3_VL_ACTIVATION_LAYERS) * _TEXT_HIDDEN_SIZE


def random_image(width, height, seed=0):
    return PIL.Image.fromarray(np.random.RandomState(seed).randint(0, 255, (height, width, 3), dtype=np.uint8))


class Ideogram46PipelineTesterConfig(BasePipelineTesterConfig):
    pipeline_class = Ideogram46Pipeline
    required_input_params_in_call_signature = frozenset(["prompt", "height", "width"])
    batch_input_params = frozenset(["prompt"])
    output_shape = (3, 16, 16)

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
                    "vocab_size": 151936,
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

        return {
            "scheduler": FlowMatchEulerDiscreteScheduler(),
            "vae": vae,
            "text_encoder": text_encoder,
            "tokenizer": tokenizer,
            "transformer": transformer,
            # The dummy components generate 16x16 images, far below the sizes the real model supports.
            "min_image_side": 16,
        }

    def get_dummy_inputs(self):
        return {
            "prompt": "a dog is dancing",
            "generator": self.get_generator(0),
            "num_inference_steps": 2,
            "height": 16,
            "width": 16,
            # Request torch outputs so tests compare torch tensors directly (see `BasePipelineTesterConfig`).
            # Note `"pt"` images are `(batch, channels, height, width)`, unlike `"np"` (`(batch, h, w, c)`).
            "output_type": "pt",
        }

    def get_pipe(self, **config):
        return self.get_pipeline(**{**self.get_dummy_components(), **config}).to(torch_device)

    def run(self, pipe, **inputs):
        """Run `pipe` on the dummy inputs (as numpy) updated with `inputs`; a `None` value drops that input."""
        all_inputs = {**self.get_dummy_inputs(), "output_type": "np", **inputs}
        return pipe(**{name: value for name, value in all_inputs.items() if value is not None}).images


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
        # Prompt upsampling runs as its own modular pipeline, hosted on the Hub.
        assert "prompt_upsampling" not in inspect.signature(self.pipeline_class.__call__).parameters
        assert "prompt_enhancer_head" not in inspect.signature(self.pipeline_class.__init__).parameters

    def test_runs_one_transformer_pass_per_step(self):
        pipe = self.get_pipe()
        calls = []
        pipe.transformer.register_forward_hook(lambda *_: calls.append(1))

        image = self.run(pipe, num_inference_steps=3)

        assert image.shape == (1, 16, 16, 3)
        assert np.isfinite(image).all()
        assert len(calls) == 3

    def test_has_no_unconditional_transformer_and_no_guidance_by_default(self):
        assert "unconditional_transformer" not in inspect.signature(Ideogram46Pipeline.__init__).parameters
        pipe = self.get_pipe()
        assert "unconditional_transformer" not in pipe.components

        # Guidance is opt-in (for LoRAs trained with caption dropout); by default each step is one transformer pass.
        call_parameters = inspect.signature(Ideogram46Pipeline.__call__).parameters
        assert call_parameters["guidance_scale"].default == 1.0
        assert "guidance_schedule" not in call_parameters
        calls = []
        pipe.transformer.register_forward_hook(lambda *_: calls.append(1))
        default = self.run(pipe, output_type="latent")
        explicit = self.run(pipe, output_type="latent", guidance_scale=1.0)
        assert len(calls) == 4
        assert torch.equal(default, explicit)

    def test_sampler_settings_are_pipeline_configs(self):
        call_parameters = inspect.signature(Ideogram46Pipeline.__call__).parameters
        assert call_parameters["num_inference_steps"].default == 12
        assert {"mu", "std", "alpha", "max_sequence_length"}.isdisjoint(call_parameters)

        pipe = self.get_pipe()
        assert (pipe.config.mu, pipe.config.std, pipe.config.alpha) == (1.25, 2.25, 0.25)
        assert pipe.config.max_sequence_length == 2048
        default = self.run(pipe, output_type="latent")
        pipe.register_to_config(alpha=0.5)
        other_alpha = self.run(pipe, output_type="latent")
        assert not torch.equal(default, other_alpha)

    def test_prompt_longer_than_max_sequence_length_raises(self):
        pipe = self.get_pipe(max_sequence_length=8)
        with pytest.raises(ValueError, match="exceeds max_sequence_length=8"):
            self.run(pipe)

    def test_reference_images(self):
        pipe = self.get_pipe()
        reference = random_image(32, 32)

        with_reference = self.run(pipe, reference_images=[[reference]])
        without_reference = self.run(pipe)

        assert with_reference.shape == (1, 16, 16, 3)
        assert np.isfinite(with_reference).all()
        assert not np.array_equal(with_reference, without_reference)

    def test_guidance_with_reference_images_drops_them_from_the_negative_pass(self):
        pipe = self.get_pipe()
        reference = random_image(32, 32)
        has_reference_tokens = []
        pipe.transformer.register_forward_hook(
            lambda _module, _args, kwargs, _output: has_reference_tokens.append(
                bool((kwargs["indicator"] == INPUT_IMAGE_LATENT_INDICATOR).any())
            ),
            with_kwargs=True,
        )

        guided = self.run(pipe, reference_images=[[reference]], guidance_scale=3.0)
        unguided = self.run(pipe, reference_images=[[reference]])

        # Two steps guided (positive with the reference, negative without), then two unguided steps.
        assert has_reference_tokens == [True, False, True, False, True, True]
        assert np.isfinite(guided).all()
        assert not np.array_equal(guided, unguided)

    def test_output_size_defaults_to_the_reference_size(self):
        pipe = self.get_pipe()
        reference = random_image(64, 32)
        default = self.run(pipe, reference_images=[[reference]], height=None, width=None)
        explicit = self.run(pipe, reference_images=[[reference]], height=32, width=64)

        assert default.shape == (1, 32, 64, 3)
        assert np.array_equal(default, explicit)

    def test_output_is_resized_to_a_reference_size_off_the_grid(self):
        pipe = self.get_pipe()
        reference = random_image(70, 37)
        assert pipe._snap_reference_size(reference.size) == (68, 36)

        assert self.run(pipe, reference_images=[[reference]], height=None, width=None).shape == (1, 37, 70, 3)
        pil = self.run(pipe, reference_images=[[reference]], height=None, width=None, output_type="pil")
        assert pil[0].size == (70, 37)
        explicit = self.run(pipe, reference_images=[[reference]], height=36, width=68)
        assert explicit.shape == (1, 36, 68, 3)

    def test_off_grid_output_is_resized_like_the_reference_code(self):
        # Ideogram's reference code resizes the decoded 8-bit image with PIL's bicubic filter.
        pipe = self.get_pipe()
        reference = random_image(70, 37)
        inputs = {"reference_images": [[reference]], "output_type": "pil", "snapback": False}
        resized = self.run(pipe, **inputs, height=None, width=None)[0]
        on_grid = self.run(pipe, **inputs, height=36, width=68)[0]

        assert resized.size == (70, 37)
        assert resized.tobytes() == on_grid.resize((70, 37), PIL.Image.Resampling.BICUBIC).tobytes()

    def test_output_size_from_references_needs_one_shared_size(self):
        pipe = self.get_pipe()
        small, wide = PIL.Image.new("RGB", (32, 32)), PIL.Image.new("RGB", (64, 32))
        inputs = {"prompt": ["a dog", "a cat"], "height": None, "width": None}
        with pytest.raises(ValueError, match="differ in size"):
            self.run(pipe, **inputs, reference_images=[[small], [wide]])
        with pytest.raises(ValueError, match="some prompts have no reference images"):
            self.run(pipe, **inputs, reference_images=[[small], []])

    def test_reference_images_need_one_list_per_prompt(self):
        pipe = self.get_pipe()
        reference = PIL.Image.new("RGB", (32, 32))
        with pytest.raises(ValueError, match="expected one list per prompt"):
            self.run(pipe, prompt=["a dog", "a cat"], reference_images=[[reference]])
        with pytest.raises(TypeError, match="must be a list of PIL images"):
            self.run(pipe, reference_images=[reference])

    def test_height_and_width_must_be_given_together(self):
        pipe = self.get_pipe()
        with pytest.raises(ValueError, match="both `height` and `width`, or neither"):
            self.run(pipe, width=None)

    def test_default_size_limits(self):
        components = self.get_dummy_components()
        del components["min_image_side"]
        pipe = self.get_pipeline(**components)
        assert pipe.config.min_image_side == 256
        assert (pipe.max_image_side, pipe.max_aspect_ratio) == (8192, 6.0)
        assert pipe.max_image_pixels == 4096 * 4096
        assert pipe.max_reference_pixels == 4096 * 4096
        assert pipe.max_reference_tokens == 20480

    def test_check_image_size(self):
        pipe = self.get_pipeline(**{**self.get_dummy_components(), "min_image_side": 256})
        for width, height in [(256, 256), (4096, 4096), (8192, 2048), (1536, 256)]:
            pipe._check_image_size("image", width, height)
        # Side too small, side too large, too many pixels, aspect ratio above 6:1.
        for width, height in [(240, 1024), (8208, 1024), (4096, 4112), (1552, 256)]:
            with pytest.raises(ValueError, match="outside the sizes the model supports"):
                pipe._check_image_size("image", width, height)

    def test_output_size_outside_supported_sizes_raises(self):
        pipe = self.get_pipe()
        with pytest.raises(ValueError, match="The output image is 128x16"):
            self.run(pipe, height=16, width=128)

    def test_reference_size_outside_supported_sizes_raises(self):
        pipe = self.get_pipe(min_image_side=64)
        with pytest.raises(ValueError, match=r"Reference image 0 \(48x64 before resizing\)"):
            self.run(pipe, height=64, width=64, reference_images=[[PIL.Image.new("RGB", (48, 64))]])
        with pytest.raises(ValueError, match="Reference image 0"):
            self.run(pipe, height=64, width=64, reference_images=[[PIL.Image.new("RGB", (512, 64))]])

    def test_save_and_load_keeps_the_configs(self, tmp_path):
        pipe = self.get_pipe(alpha=0.5)
        expected = self.run(pipe, output_type="latent")
        pipe.save_pretrained(tmp_path)
        loaded = Ideogram46Pipeline.from_pretrained(tmp_path).to(torch_device)
        loaded.set_progress_bar_config(disable=True)

        assert (loaded.config.min_image_side, loaded.config.alpha) == (16, 0.5)
        # The weights round-trip exactly, but loaded weights can sit at a different memory alignment, which changes
        # the CPU matmul kernel's rounding in the last bit.
        assert torch.allclose(expected, self.run(loaded, output_type="latent"), atol=1e-5, rtol=0)

    def test_text_encoder_leaves_the_text_config_unchanged(self):
        pipe = self.get_pipe()
        config = pipe.text_encoder.language_model.config
        assert getattr(config, "tie_last_hidden_states", None) is None
        self.run(pipe)
        assert getattr(config, "tie_last_hidden_states", None) is None

    def test_snapback_without_opencv_raises_before_generating(self, monkeypatch):
        pipe = self.get_pipe()
        calls = []
        pipe.transformer.register_forward_hook(lambda *_: calls.append(1))
        monkeypatch.setattr(pipeline_ideogram4_6, "is_opencv_available", lambda: False)

        with pytest.raises(ImportError, match="Snapback needs `opencv-python`"):
            self.run(pipe, reference_images=[[random_image(16, 16)]])
        assert not calls
        # Without references, or with snapback off, opencv is not needed.
        self.run(pipe)
        self.run(pipe, reference_images=[[random_image(16, 16)]], snapback=False)

    @pytest.mark.skipif(
        not (is_peft_available() and is_peft_version(">=", "0.22.0")),
        reason="transformers' `add_adapter` needs peft>=0.22",
    )
    def test_refuses_to_encode_while_a_text_encoder_lora_is_on(self):
        # The magic-prompt LoRA shares the text encoder; it must be off while prompts are encoded for generation.
        from peft import LoraConfig

        pipe = self.get_pipe()
        expected = self.run(pipe)
        lora = LoraConfig(r=4, target_modules=["q_proj", "v_proj"], init_lora_weights=False)
        pipe.text_encoder.add_adapter(lora, adapter_name="magic_prompt")
        with pytest.raises(ValueError, match="disable_adapters"):
            self.run(pipe)
        pipe.text_encoder.disable_adapters()
        assert np.array_equal(self.run(pipe), expected)


class TestIdeogram46PipelineMemory(Ideogram46PipelineTesterConfig, MemoryTesterMixin):
    """Memory optimization tests (CPU offload, group offload, layerwise casting) for the Ideogram 4.6 dev pipeline."""


class TestIdeogram46PipelineLoRA(Ideogram46PipelineTesterConfig, LoraTesterMixin):
    """LoRA tests for the Ideogram 4.6 dev pipeline."""


class TestIdeogram46PipelineLoRAMemory(Ideogram46PipelineTesterConfig, LoraMemoryTesterMixin):
    """LoRA offloading tests for the Ideogram 4.6 dev pipeline."""


@pytest.mark.skipif(not is_opencv_available(), reason="snapback needs opencv")
class TestIdeogram46PipelineSnapback(Ideogram46PipelineTesterConfig, BasePipelineOutputMixin):
    """The dummy model's output shares nothing with its reference, so these tests stub the VAE decoder to return the
    reference drifted by one level with its top-left corner repainted, at the size being decoded."""

    reference = random_image(64, 32)

    def _fake_decode(self, z, return_dict=False):
        height, width = z.shape[-2:]
        array = np.asarray(self.reference.resize((width, height)), np.float32) + 1
        array[:8, :8] = 250
        image = torch.from_numpy(array.clip(0, 255) / 127.5 - 1).permute(2, 0, 1)
        return (image.unsqueeze(0).repeat(z.shape[0], 1, 1, 1).to(z.device),)

    def get_pipe(self, **config):
        pipe = super().get_pipe(**config)
        pipe.vae.decode = self._fake_decode
        return pipe

    def test_snapback_is_applied_by_default(self):
        pipe = self.get_pipe()
        inputs = {"reference_images": [[self.reference]], "height": 32, "width": 64}

        raw = self.run(pipe, **inputs, output_type="pil", snapback=False)[0]
        snapped = self.run(pipe, **inputs, output_type="pil")[0]
        snapped_np = self.run(pipe, **inputs)[0]

        expected = diff_snapback(raw, self.reference)
        assert snapped.tobytes() == expected.tobytes()
        assert snapped.tobytes() != raw.tobytes()
        assert np.array_equal(snapped_np, pipe.image_processor.pil_to_numpy(expected)[0])

    def test_snapback_skips_text_to_image_and_other_sizes(self):
        pipe = self.get_pipe()
        inputs = {
            "prompt": ["make the dog red", "a cat"],
            "reference_images": [[self.reference], []],
            "num_images_per_prompt": 2,
            "height": 32,
            "width": 64,
        }

        raw = self.run(pipe, **inputs, snapback=False)
        snapped = self.run(pipe, **inputs)
        reframed_raw = self.run(pipe, **{**inputs, "height": 16, "width": 16}, snapback=False)
        reframed = self.run(pipe, **{**inputs, "height": 16, "width": 16})

        assert not np.array_equal(snapped[:2], raw[:2])
        assert np.array_equal(snapped[2:], raw[2:])
        assert np.array_equal(reframed, reframed_raw)


def test_resolution_aware_mu():
    assert _resolution_aware_mu(512, 512, base_mu=1.25, alpha=0.25) == 1.25
    assert _resolution_aware_mu(2048, 2048, base_mu=1.25, alpha=0.25) == pytest.approx(1.25 + 0.25 * math.log(16.0))


def test_logit_normal_sigmas():
    # sigma(u) = sigmoid(mu + std * ndtri(u)) at u = 1 - i / N, so u = 0.5 gives exactly sigmoid(mu).
    sigmas = _logit_normal_sigmas(4, mu=1.25, std=2.25)

    assert sigmas.shape == (4,)
    assert (sigmas[:-1] > sigmas[1:]).all()
    assert sigmas[2].item() == pytest.approx(1.0 / (1.0 + math.exp(-1.25)), abs=1e-6)
    # The first entry is (almost) pure noise, clamped at logsnr_max = 18.
    assert sigmas[0].item() == pytest.approx(1.0 - 1.0 / (1.0 + math.exp(9.0)), abs=1e-6)


def test_ideogram46_lazy_transformers_version_check(monkeypatch):
    import importlib
    import sys

    module_name = "diffusers.pipelines.ideogram4_6.pipeline_ideogram4_6"
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    monkeypatch.setattr("diffusers.utils.import_utils.is_transformers_version", lambda *args, **kwargs: True)

    mod = importlib.import_module(module_name)
    with pytest.raises(ImportError, match="transformers>=5.18.0"):
        mod.Ideogram46Pipeline(None, None, None, None, None)
