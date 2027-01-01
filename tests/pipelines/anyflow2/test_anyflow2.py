# Copyright 2026 The AnyFlow Team, NVIDIA Corp., and The HuggingFace Team. All rights reserved.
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

import torch
from transformers import AutoConfig, AutoTokenizer, T5EncoderModel

from diffusers import (
    AutoencoderKLWan,
    FlowMapEulerDiscreteScheduler,
    Flux1AnyFlow2Pipeline,
    Flux1AnyFlow2Transformer2DModel,
    Flux3AnyFlow2Pipeline,
    Flux3AnyFlow2Transformer2DModel,
    WanAnyFlow2Pipeline,
    WanAnyFlow2Transformer3DModel,
)

from ...testing_utils import enable_full_determinism, torch_device
from ..testing_utils import BasePipelineTesterConfig, PipelineTesterMixin


enable_full_determinism()


class WanAnyFlow2PipelineTesterConfig(BasePipelineTesterConfig):
    pipeline_class = WanAnyFlow2Pipeline
    required_input_params_in_call_signature = frozenset(
        ["prompt", "negative_prompt", "height", "width", "guidance_scale", "prompt_embeds", "negative_prompt_embeds"]
    )
    batch_input_params = frozenset(["prompt"])
    output_shape = (9, 3, 16, 16)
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
        scheduler = FlowMapEulerDiscreteScheduler(shift=10.0, final_step_size_scale=0.3)
        config = AutoConfig.from_pretrained("hf-internal-testing/tiny-random-t5")
        text_encoder = T5EncoderModel(config).eval()
        tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-t5")

        torch.manual_seed(0)
        transformer = WanAnyFlow2Transformer3DModel(
            patch_size=(1, 2, 2),
            num_attention_heads=2,
            attention_head_dim=12,
            in_channels=16,
            out_channels=16,
            text_dim=32,
            freq_dim=256,
            ffn_dim=32,
            num_layers=1,
            cross_attn_norm=True,
            qk_norm="rms_norm_across_heads",
            rope_max_seq_len=32,
        )
        transformer.setup_continuous_basis_model(num_horizon_basis=8, shift=10.0)

        return {
            "transformer": transformer,
            "vae": vae,
            "scheduler": scheduler,
            "text_encoder": text_encoder,
            "tokenizer": tokenizer,
        }

    def get_dummy_inputs(self):
        return {
            "prompt": "dance monkey",
            "negative_prompt": "negative",
            "generator": self.get_generator(0),
            "num_inference_steps": 2,
            "guidance_scale": 1.0,
            "height": 16,
            "width": 16,
            "num_frames": 9,
            "max_sequence_length": 16,
            "output_type": "pt",
        }


class TestWanAnyFlow2Pipeline(WanAnyFlow2PipelineTesterConfig, PipelineTesterMixin):
    def test_callback_on_step_end(self):
        pipe = self.get_pipeline().to(torch_device)
        seen_steps = []

        def callback(pipeline, step_idx, timestep, callback_kwargs):
            seen_steps.append(step_idx)
            assert "latents" in callback_kwargs
            return callback_kwargs

        inputs = self.get_dummy_inputs()
        inputs["callback_on_step_end"] = callback
        pipe(**inputs)
        assert seen_steps == [0, 1]


class TestFluxAnyFlow2Pipelines:
    def test_flux1_anyflow2_pipeline_latent_output(self):
        transformer = Flux1AnyFlow2Transformer2DModel(
            patch_size=1,
            in_channels=16,
            num_layers=1,
            num_single_layers=1,
            attention_head_dim=8,
            num_attention_heads=2,
            joint_attention_dim=16,
            pooled_projection_dim=8,
            axes_dims_rope=(2, 2, 4),
            guidance_embeds=True,
        ).eval()
        transformer.setup_continuous_basis_model(num_horizon_basis=8, shift=3.2)
        scheduler = FlowMapEulerDiscreteScheduler(num_train_timesteps=1, shift=3.2)
        pipe = Flux1AnyFlow2Pipeline(transformer=transformer, scheduler=scheduler)
        out = pipe(
            prompt_embeds=torch.randn(1, 3, 16),
            pooled_prompt_embeds=torch.randn(1, 8),
            height=32,
            width=32,
            num_inference_steps=2,
            generator=torch.Generator("cpu").manual_seed(0),
            output_type="latent",
        ).images
        assert out.shape == (1, 4, 4, 4)

    def test_flux3_anyflow2_pipeline_latent_output(self):
        transformer = Flux3AnyFlow2Transformer2DModel(
            in_channels=8,
            num_layers=1,
            num_single_layers=1,
            attention_head_dim=8,
            num_attention_heads=2,
            joint_attention_dim=16,
            axes_dims_rope=(2, 2, 2, 2),
        ).eval()
        transformer.setup_continuous_basis_model(num_horizon_basis=8, shift=6.93)
        scheduler = FlowMapEulerDiscreteScheduler(num_train_timesteps=1, shift=6.93)
        pipe = Flux3AnyFlow2Pipeline(transformer=transformer, scheduler=scheduler)
        out = pipe(
            prompt_embeds=[torch.randn(3, 16)],
            height=32,
            width=32,
            num_inference_steps=2,
            generator=torch.Generator("cpu").manual_seed(0),
            output_type="latent",
        ).images
        assert out.shape == (1, 8, 2, 2)

    def test_minimax_h3_anyflow2_blocks_instantiate(self):
        from diffusers.pipelines.anyflow2.pipeline_minimax_h3_anyflow2 import MiniMaxH3AnyFlow2Blocks
        from diffusers.pipelines.anyflow2.pipeline_minimax_h3_ref2va_anyflow2 import MiniMaxH3AnyFlow2Ref2VABlocks

        t2va_blocks = MiniMaxH3AnyFlow2Blocks()
        ref2va_blocks = MiniMaxH3AnyFlow2Ref2VABlocks()
        assert t2va_blocks is not None
        assert ref2va_blocks is not None
