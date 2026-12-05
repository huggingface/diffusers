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

import json
from contextlib import contextmanager
from unittest import mock

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import AutoTokenizer

from diffusers import (
    AutoencoderKLWan,
    Cosmos3OmniPipeline,
    Cosmos3OmniTransformer,
    SeaCacheConfig,
    UniPCMultistepScheduler,
    apply_sea_cache,
)
from diffusers.models.transformers.transformer_cosmos3 import Cosmos3KVCache
from diffusers.pipelines.cosmos.mixed_precision import FIRST_LAST_N_FP8_POLICY, Cosmos3MixedPrecisionConfig
from diffusers.pipelines.cosmos.pipeline_cosmos3_omni import _preprocess_conditioning_image

from ...testing_utils import enable_full_determinism, torch_device
from ..testing_utils import BasePipelineTesterConfig, MemoryTesterMixin, PipelineTesterMixin


enable_full_determinism()


class Cosmos3OmniPipelineTesterConfig(BasePipelineTesterConfig):
    pipeline_class = Cosmos3OmniPipeline
    required_input_params_in_call_signature = frozenset(
        ["prompt", "height", "width", "guidance_scale", "negative_prompt"]
    )
    batch_input_params = frozenset(["prompt", "negative_prompt"])
    output_shape = (3, 16, 16)
    # Cosmos3 Omni generates one video per call, so it exposes neither `num_images_per_prompt` (the base default)
    # nor the `num_videos_per_prompt` the other Cosmos pipelines take.
    optional_input_params = frozenset(["num_inference_steps", "generator", "latents", "output_type", "return_dict"])

    def get_dummy_components(self):
        torch.manual_seed(0)
        transformer = Cosmos3OmniTransformer(
            head_dim=6,
            hidden_act="relu2",
            hidden_size=6,
            intermediate_size=12,
            latent_channel=16,
            latent_patch_size=1,
            num_attention_heads=1,
            num_hidden_layers=1,
            num_key_value_heads=1,
            patch_latent_dim=16,
            qk_norm_for_text=False,
            rms_norm_eps=1e-5,
            rope_axes_dim=[1, 1, 1],
            vocab_size=151657,
        )

        torch.manual_seed(0)
        vae = AutoencoderKLWan(
            base_dim=3,
            z_dim=16,
            dim_mult=[1, 1, 1, 1],
            num_res_blocks=1,
            temperal_downsample=[False, True, True],
        )

        text_tokenizer = AutoTokenizer.from_pretrained(
            "hf-internal-testing/tiny-cosmos3-modular-pipe", subfolder="text_tokenizer"
        )

        return {
            "transformer": transformer,
            "text_tokenizer": text_tokenizer,
            "vae": vae,
            "scheduler": UniPCMultistepScheduler(),
            "sound_tokenizer": None,
            # The inherited components test omits config flags and needs a non-None safety checker.
            "safety_checker": mock.Mock(spec=["check_text_safety", "check_video_safety"]),
            "enable_safety_checker": False,
        }

    def get_dummy_inputs(self):
        return {
            "prompt": "a dog",
            "negative_prompt": "bad quality",
            "height": 16,
            "width": 16,
            "num_frames": 1,
            "num_inference_steps": 2,
            "guidance_scale": 1.0,
            "generator": self.get_generator(0),
            # Request torch outputs so tests compare torch tensors directly (see `BasePipelineTesterConfig`).
            "output_type": "pt",
            "use_system_prompt": False,
            "add_resolution_template": False,
            "add_duration_template": False,
        }


class TestCosmos3OmniPipeline(Cosmos3OmniPipelineTesterConfig, PipelineTesterMixin):
    def test_inference(self):
        pipe = self.get_pipeline().to(torch_device)

        video = pipe(**self.get_dummy_inputs()).video

        assert video[0].shape == self.output_shape

    def test_mixed_precision_policy_resolves_through_torch_compile(self, tmp_path):
        # `pipe.transformer = torch.compile(pipe.transformer)` wraps the model, and the checkpoint's step policy
        # must still resolve, or every step silently runs W8A8 instead of the checkpoint's W8A16 first/last steps.
        transformer = self.get_dummy_components()["transformer"]
        transformer.save_config(tmp_path)
        config_path = tmp_path / "config.json"
        config = json.loads(config_path.read_text())
        config["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "FP8",
            "runtime": {"diffusion_step_policy": FIRST_LAST_N_FP8_POLICY},
        }
        config_path.write_text(json.dumps(config))
        # `from_pretrained` records the checkpoint path, and the on-disk config is the only source of the policy.
        transformer.register_to_config(_name_or_path=str(tmp_path))

        policy = Cosmos3MixedPrecisionConfig.resolve(transformer)
        assert policy.format == "fp8"
        assert Cosmos3MixedPrecisionConfig.resolve(torch.compile(transformer, backend="eager")) == policy

    def test_fp32_sampling_state_keeps_transformer_inputs_in_model_dtype(self):
        pipeline = self.pipeline_class(**self.get_dummy_components()).to(torch_device)
        pipeline.transformer.to(dtype=torch.float16)
        pipeline.set_progress_bar_config(disable=None)
        transformer_input_dtypes = []
        callback_latent_dtypes = []

        def transformer_forward(**kwargs):
            vision_tokens = kwargs["vision_tokens"][0]
            transformer_input_dtypes.append(vision_tokens.dtype)
            return ([torch.zeros_like(vision_tokens)], None, None)

        def callback_on_step_end(_pipeline, _step_index, _timestep, callback_kwargs):
            callback_latent_dtypes.append(callback_kwargs["latents"].dtype)
            return {"latents": callback_kwargs["latents"].to(torch.float16)}

        inputs = self.get_dummy_inputs()
        inputs.update(
            output_type="latent",
            enable_safety_check=False,
            callback_on_step_end=callback_on_step_end,
        )
        with mock.patch.object(pipeline.transformer, "forward", side_effect=transformer_forward):
            latents = pipeline(**inputs).video

        assert transformer_input_dtypes
        assert all(dtype == torch.float16 for dtype in transformer_input_dtypes)
        assert callback_latent_dtypes
        assert all(dtype == torch.float32 for dtype in callback_latent_dtypes)
        assert latents.dtype == torch.float32

    def test_transformer_cache_contexts_receive_exact_scheduler_info(self):
        pipeline = self.pipeline_class(**self.get_dummy_components()).to(torch_device)
        pipeline.set_progress_bar_config(disable=None)
        observed = []

        @contextmanager
        def record_context(name, **info):
            observed.append((name, info.get("step_index"), info.get("sigma"), info.get("num_inference_steps")))
            yield

        inputs = self.get_dummy_inputs()
        inputs["guidance_scale"] = 2.0
        with mock.patch.object(pipeline.transformer, "cache_context", side_effect=record_context):
            pipeline(**inputs)

        assert [name for name, _, _, _ in observed] == ["cond", "uncond", "cond", "uncond"]
        for call_index, (_, step_index, sigma, num_steps) in enumerate(observed):
            expected_step = call_index // 2
            assert step_index == expected_step
            torch.testing.assert_close(sigma, float(pipeline.scheduler.sigmas[expected_step]))
            assert num_steps == pipeline.num_timesteps

    def test_cosmos3_tokenize_prompt_uses_checkpoint_system_prompt_default(self):
        components = self.get_dummy_components()
        components["default_use_system_prompt"] = False
        pipeline = self.get_pipeline(**components)

        with mock.patch.object(
            pipeline.text_tokenizer,
            "apply_chat_template",
            wraps=pipeline.text_tokenizer.apply_chat_template,
        ) as apply_chat_template:
            pipeline.tokenize_prompt("A prompt", num_frames=1, add_resolution_template=False)

        assert all(call.args[0][0]["role"] == "user" for call in apply_chat_template.call_args_list)

    def test_i2v_image_preprocessing_preserves_aspect_ratio(self):
        image = np.zeros((2, 4, 3), dtype=np.uint8)
        image[:, 0] = [255, 0, 0]
        image[:, 1] = [0, 255, 0]
        image[:, 2] = [0, 0, 255]
        image[:, 3] = [255, 255, 255]

        actual = _preprocess_conditioning_image(Image.fromarray(image), height=2, width=2)
        expected_pixels = torch.tensor(
            [[[[0, 0], [0, 0]], [[255, 0], [255, 0]], [[0, 255], [0, 255]]]], dtype=torch.float32
        )
        expected = expected_pixels / 127.5 - 1.0

        torch.testing.assert_close(actual, expected)

    def test_i2v_pipeline_uses_native_preprocessing(self):
        pipeline = self.get_pipeline().to(torch_device)

        image = np.zeros((16, 32, 3), dtype=np.uint8)
        image[:, :8] = [255, 0, 0]
        image[:, 8:24] = [0, 255, 0]
        image[:, 24:] = [0, 0, 255]
        center_crop = Image.fromarray(image[:, 8:24])
        inputs = self.get_dummy_inputs()
        inputs.update(image=Image.fromarray(image), num_frames=5, output_type="latent")

        wide_output = pipeline(**inputs).video
        inputs.update(image=center_crop, generator=self.get_generator(0))
        crop_output = pipeline(**inputs).video

        torch.testing.assert_close(wide_output, crop_output)

    @pytest.mark.parametrize("guidance_scale", [1.0, 2.0], ids=["no_cfg", "cfg"])
    def test_text_kv_reuse_matches_recompute(self, guidance_scale):
        pipeline = self.get_pipeline().to(torch_device)
        pipeline.set_progress_bar_config(disable=None)

        def run(prompt, use_kv_cache):
            inputs = self.get_dummy_inputs()
            inputs.update(
                prompt=prompt,
                guidance_scale=guidance_scale,
                num_inference_steps=3,
                output_type="latent",
                use_kv_cache=use_kv_cache,
            )
            return pipeline(**inputs).video

        # Count the text-pathway MLP calls of one layer to check that the cache is actually used.
        text_mlp_calls = 0

        def count_text_mlp_calls(_module, _args, _output):
            nonlocal text_mlp_calls
            text_mlp_calls += 1

        pipeline.transformer.layers[0].mlp.register_forward_hook(count_text_mlp_calls)
        num_branches = 2 if guidance_scale > 1.0 else 1

        # Two calls with different prompts: the text keys/values of the first call must not leak into the second.
        prompts = ["a dog", "a cat sitting on a red mat"]
        # The caches are cleared after the denoising loop, before decoding.
        original_clear = Cosmos3KVCache.clear
        cleared = []

        def tracking_clear(cache):
            original_clear(cache)
            cleared.append(all(layer.k is None and layer.v is None for layer in cache.layer_caches))

        with mock.patch.object(Cosmos3KVCache, "clear", tracking_clear):
            reused = [run(prompt, use_kv_cache=True) for prompt in prompts]
        assert cleared == [True] * (len(prompts) * num_branches)
        assert text_mlp_calls == len(prompts) * num_branches
        # Reference: the text pathway recomputed on every step.
        text_mlp_calls = 0
        recomputed = [run(prompt, use_kv_cache=False) for prompt in prompts]
        assert text_mlp_calls == len(prompts) * num_branches * 3

        for reused_video, recomputed_video in zip(reused, recomputed):
            assert torch.equal(reused_video, recomputed_video)

    def test_text_kv_reuse_off_with_cache_hooks(self):
        # Hooks added with `apply_*` (not only `enable_cache`) must turn the text KV cache off instead of failing.
        pipeline = self.get_pipeline().to(torch_device)
        pipeline.set_progress_bar_config(disable=None)
        apply_sea_cache(pipeline.transformer, SeaCacheConfig())
        assert pipeline.transformer._has_kv_cache_incompatible_hooks()

        inputs = self.get_dummy_inputs()
        inputs.update(guidance_scale=2.0, num_inference_steps=3, output_type="latent")
        assert pipeline(**inputs).video is not None

    @pytest.mark.skip("Cosmos3 currently supports one prompt per pipeline call.")
    def test_inference_batch_consistent(self):
        pass

    @pytest.mark.skip("Cosmos3 currently supports one prompt per pipeline call.")
    def test_inference_batch_single_identical(self):
        pass


class TestCosmos3OmniPipelineMemory(Cosmos3OmniPipelineTesterConfig, MemoryTesterMixin):
    """Memory optimization tests (CPU offload, group offload, layerwise casting) for the Cosmos3 Omni pipeline."""
