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


from contextlib import contextmanager
from unittest import mock

import torch
from transformers import AutoConfig, AutoTokenizer, T5EncoderModel

from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, WanPipeline, WanTransformer3DModel

from ...testing_utils import assert_tensors_close, torch_device
from ..testing_utils import (
    BasePipelineTesterConfig,
    LoraMemoryTesterMixin,
    LoraTesterMixin,
    MemoryTesterMixin,
    PipelineTesterMixin,
)


class WanPipelineTesterConfig(BasePipelineTesterConfig):
    pipeline_class = WanPipeline
    required_input_params_in_call_signature = frozenset(
        ["prompt", "negative_prompt", "height", "width", "guidance_scale", "prompt_embeds", "negative_prompt_embeds"]
    )
    batch_input_params = frozenset(["prompt"])
    output_shape = (9, 3, 16, 16)
    # Wan is a video pipeline: it exposes `num_videos_per_prompt`, not the base default `num_images_per_prompt`.
    optional_input_params = frozenset(
        ["num_inference_steps", "num_videos_per_prompt", "generator", "latents", "output_type", "return_dict"]
    )

    def get_dummy_components(self):
        torch.manual_seed(0)
        vae = AutoencoderKLWan(
            base_dim=3,
            z_dim=16,
            dim_mult=[1, 1, 1, 1],
            num_res_blocks=1,
            temperal_downsample=[False, True, True],
        )

        torch.manual_seed(0)
        # TODO: impl FlowDPMSolverMultistepScheduler
        scheduler = FlowMatchEulerDiscreteScheduler(shift=7.0)
        config = AutoConfig.from_pretrained("hf-internal-testing/tiny-random-t5")
        # `eval()` because a directly constructed model stays in training mode, which leaves T5's
        # dropout active and makes the pipeline outputs non-deterministic across calls.
        text_encoder = T5EncoderModel(config).eval()
        tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-t5")

        torch.manual_seed(0)
        transformer = WanTransformer3DModel(
            patch_size=(1, 2, 2),
            num_attention_heads=2,
            attention_head_dim=12,
            in_channels=16,
            out_channels=16,
            text_dim=32,
            freq_dim=256,
            ffn_dim=32,
            num_layers=2,
            cross_attn_norm=True,
            qk_norm="rms_norm_across_heads",
            rope_max_seq_len=32,
        )

        return {
            "transformer": transformer,
            "vae": vae,
            "scheduler": scheduler,
            "text_encoder": text_encoder,
            "tokenizer": tokenizer,
            "transformer_2": None,
        }

    def get_dummy_inputs(self):
        return {
            "prompt": "dance monkey",
            "negative_prompt": "negative",  # TODO
            "generator": self.get_generator(0),
            "num_inference_steps": 2,
            "guidance_scale": 6.0,
            "height": 16,
            "width": 16,
            "num_frames": 9,
            "max_sequence_length": 16,
            # Request torch outputs so tests compare torch tensors directly (see `BasePipelineTesterConfig`).
            "output_type": "pt",
        }


class TestWanPipeline(WanPipelineTesterConfig, PipelineTesterMixin):
    def test_guidance_uses_float32_predictions(self):
        vae = AutoencoderKLWan(base_dim=3, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1)
        transformer = WanTransformer3DModel(
            patch_size=(1, 2, 2),
            num_attention_heads=2,
            attention_head_dim=12,
            in_channels=16,
            out_channels=16,
            text_dim=32,
            ffn_dim=32,
            num_layers=1,
        ).to(dtype=torch.bfloat16)
        shape = (1, 16, 1, 2, 2)
        conditional = torch.full(shape, 0.9375, dtype=torch.bfloat16)
        unconditional = torch.full(shape, 0.1, dtype=torch.bfloat16)
        prompt_embeds = torch.zeros(1, 2, 32, dtype=torch.bfloat16)
        guidance_scale = 5.0
        prediction = unconditional.float() + guidance_scale * (conditional.float() - unconditional.float())

        for expand_timesteps in (False, True):
            scheduler = FlowMatchEulerDiscreteScheduler()
            pipe = WanPipeline(None, None, vae, scheduler, transformer, expand_timesteps=expand_timesteps)
            latents = torch.zeros(shape, dtype=torch.float32)

            with mock.patch.object(transformer, "forward", side_effect=[(conditional,), (unconditional,)]):
                observed = pipe(
                    prompt_embeds=prompt_embeds,
                    negative_prompt_embeds=prompt_embeds,
                    height=16,
                    width=16,
                    num_frames=1,
                    num_inference_steps=1,
                    guidance_scale=guidance_scale,
                    latents=latents.clone(),
                    output_type="latent",
                ).frames

            reference_scheduler = FlowMatchEulerDiscreteScheduler.from_config(scheduler.config)
            reference_scheduler.set_timesteps(1)
            expected = reference_scheduler.step(prediction, reference_scheduler.timesteps[0], latents).prev_sample
            assert observed.dtype == torch.float32
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)

    def test_transformer_cache_contexts_receive_exact_scheduler_info(self):
        pipe = self.get_pipeline().to(torch_device)
        observed = []

        @contextmanager
        def record_context(name, **info):
            observed.append((name, info.get("step_index"), info.get("sigma"), info.get("num_inference_steps")))
            yield

        with mock.patch.object(pipe.transformer, "cache_context", side_effect=record_context):
            pipe(**self.get_dummy_inputs())

        assert [name for name, _, _, _ in observed] == ["cond", "uncond", "cond", "uncond"]
        for call_index, (_, step_index, sigma, num_inference_steps) in enumerate(observed):
            expected_step = call_index // 2
            assert step_index == expected_step
            torch.testing.assert_close(sigma, float(pipe.scheduler.sigmas[expected_step]))
            assert num_inference_steps == 2

    def test_inference(self):
        # Run on CPU: the expected slice below is CPU-specific.
        pipe = self.get_pipeline()

        inputs = self.get_dummy_inputs()
        video = pipe(**inputs).frames
        generated_video = video[0]
        assert generated_video.shape == self.output_shape

        # fmt: off
        expected_slice = torch.tensor([0.4525, 0.452, 0.4485, 0.4534, 0.4524, 0.4529, 0.454, 0.453, 0.5127, 0.5326, 0.5204, 0.5253, 0.5439, 0.5424, 0.5133, 0.5078])
        # fmt: on

        generated_slice = generated_video.flatten()
        generated_slice = torch.cat([generated_slice[:8], generated_slice[-8:]])
        assert_tensors_close(generated_slice, expected_slice, atol=1e-3)

    def test_save_load_optional_components(self, tmp_path, expected_max_difference=1e-4):
        # `_optional_components` lists both `transformer` and `transformer_2`, but only `transformer_2` is optional
        # for this wan2.1 t2v pipeline. The base test nulls every optional component, which would drop the required
        # `transformer` and leave no denoiser, so restrict this to `transformer_2`.
        pipe = self.get_pipeline().to(torch_device)
        pipe.transformer_2 = None

        inputs = self.get_dummy_inputs()
        output = pipe(**inputs)[0]

        pipe.save_pretrained(tmp_path, safe_serialization=False)
        pipe_loaded = self.pipeline_class.from_pretrained(tmp_path)
        pipe_loaded.to(torch_device)
        pipe_loaded.set_progress_bar_config(disable=None)

        assert pipe_loaded.transformer_2 is None, "`transformer_2` did not stay set to None after loading."

        inputs = self.get_dummy_inputs()
        output_loaded = pipe_loaded(**inputs)[0]

        assert_tensors_close(
            output_loaded,
            output,
            atol=expected_max_difference,
            msg="Output changed after dropping the optional component.",
        )


class TestWanPipelineMemory(WanPipelineTesterConfig, MemoryTesterMixin):
    pass


class TestWanPipelineLoRA(WanPipelineTesterConfig, LoraTesterMixin):
    """LoRA tests for the Wan pipeline."""


class TestWanPipelineLoRAMemory(WanPipelineTesterConfig, LoraMemoryTesterMixin):
    """LoRA x memory-optimization tests for the Wan pipeline."""
