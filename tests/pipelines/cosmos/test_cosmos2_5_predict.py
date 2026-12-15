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

import PIL.Image
import pytest
import torch
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration, Qwen2Tokenizer

from diffusers import (
    AutoencoderKLWan,
    Cosmos2_5_PredictBasePipeline,
    CosmosTransformer3DModel,
    UniPCMultistepScheduler,
)

from ...testing_utils import enable_full_determinism
from ..testing_utils import BasePipelineTesterConfig, MemoryTesterMixin, PipelineTesterMixin
from .cosmos_guardrail import DummyCosmosSafetyChecker
from .testing_utils import CosmosSafetyCheckerTesterMixin


enable_full_determinism()


class Cosmos2_5_PredictBaseWrapper(Cosmos2_5_PredictBasePipeline):
    @staticmethod
    def from_pretrained(*args, **kwargs):
        if "safety_checker" not in kwargs or kwargs["safety_checker"] is None:
            safety_checker = DummyCosmosSafetyChecker()
            device_map = kwargs.get("device_map", "cpu")
            dtype = kwargs.get("dtype")
            if device_map is not None or dtype is not None:
                safety_checker = safety_checker.to(device_map, dtype=dtype)
            kwargs["safety_checker"] = safety_checker
        return Cosmos2_5_PredictBasePipeline.from_pretrained(*args, **kwargs)


class Cosmos2_5_PredictPipelineTesterConfig(BasePipelineTesterConfig):
    pipeline_class = Cosmos2_5_PredictBaseWrapper
    required_input_params_in_call_signature = frozenset(
        ["prompt", "height", "width", "guidance_scale", "negative_prompt", "prompt_embeds", "negative_prompt_embeds"]
    )
    batch_input_params = frozenset(["prompt", "negative_prompt"])
    output_shape = (3, 3, 32, 32)
    # Cosmos2.5 predict is a video pipeline: it exposes `num_videos_per_prompt`, not `num_images_per_prompt`.
    optional_input_params = frozenset(
        ["num_inference_steps", "num_videos_per_prompt", "generator", "latents", "output_type", "return_dict"]
    )

    def get_dummy_components(self):
        torch.manual_seed(0)
        transformer = CosmosTransformer3DModel(
            in_channels=16 + 1,
            out_channels=16,
            num_attention_heads=2,
            attention_head_dim=16,
            num_layers=2,
            mlp_ratio=2,
            text_embed_dim=32,
            adaln_lora_dim=4,
            max_size=(4, 32, 32),
            patch_size=(1, 2, 2),
            rope_scale=(2.0, 1.0, 1.0),
            concat_padding_mask=True,
            extra_pos_embed_type="learnable",
        )

        torch.manual_seed(0)
        vae = AutoencoderKLWan(
            base_dim=3,
            z_dim=16,
            dim_mult=[1, 1, 1, 1],
            num_res_blocks=1,
            temperal_downsample=[False, True, True],
        )

        torch.manual_seed(0)
        scheduler = UniPCMultistepScheduler()

        torch.manual_seed(0)
        config = Qwen2_5_VLConfig(
            text_config={
                "hidden_size": 16,
                "intermediate_size": 16,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "rope_scaling": {
                    "mrope_section": [1, 1, 2],
                    "rope_type": "default",
                    "type": "default",
                },
                "rope_theta": 1000000.0,
            },
            vision_config={
                "depth": 2,
                "hidden_size": 16,
                "intermediate_size": 16,
                "num_heads": 2,
                "out_hidden_size": 16,
            },
            hidden_size=16,
            vocab_size=152064,
            vision_end_token_id=151653,
            vision_start_token_id=151652,
            vision_token_id=151654,
        )
        text_encoder = Qwen2_5_VLForConditionalGeneration(config)
        tokenizer = Qwen2Tokenizer.from_pretrained("hf-internal-testing/tiny-random-Qwen2VLForConditionalGeneration")

        return {
            "transformer": transformer,
            "vae": vae,
            "scheduler": scheduler,
            "text_encoder": text_encoder,
            "tokenizer": tokenizer,
            "safety_checker": DummyCosmosSafetyChecker(),
        }

    def get_dummy_inputs(self):
        return {
            "prompt": "dance monkey",
            "negative_prompt": "bad quality",
            "generator": self.get_generator(0),
            "num_inference_steps": 2,
            "guidance_scale": 3.0,
            "height": 32,
            "width": 32,
            "num_frames": 3,
            "max_sequence_length": 16,
            # Request torch outputs so tests compare torch tensors directly (see `BasePipelineTesterConfig`).
            "output_type": "pt",
        }


class TestCosmos2_5_PredictPipeline(
    Cosmos2_5_PredictPipelineTesterConfig, CosmosSafetyCheckerTesterMixin, PipelineTesterMixin
):
    def test_inference(self):
        pipe = self.get_pipeline()

        video = pipe(**self.get_dummy_inputs()).frames
        generated_video = video[0]

        assert generated_video.shape == self.output_shape
        assert torch.isfinite(generated_video).all()

    def test_inference_batch_single_identical(self, batch_size=2, expected_max_diff=1e-2):
        super().test_inference_batch_single_identical(batch_size=batch_size, expected_max_diff=expected_max_diff)

    def test_conditioning_num_videos_per_prompt_with_generator_list(self):
        pipe = self.get_pipeline()
        pipe.set_progress_bar_config(disable=True)
        num_videos_per_prompt = 2

        # Image conditioning with num_videos_per_prompt > 1 and generator list
        image = PIL.Image.new("RGB", (32, 32), color=(64, 128, 192))
        image_singles = []
        for idx in range(num_videos_per_prompt):
            inputs = self.get_dummy_inputs()
            inputs.update(image=image, generator=self.get_generator(idx))
            image_singles.append(pipe(**inputs).frames[0])
        expected_image = torch.stack(image_singles)

        image_batched_inputs = self.get_dummy_inputs()
        image_batched_inputs.update(
            image=image,
            num_videos_per_prompt=num_videos_per_prompt,
            generator=[self.get_generator(i) for i in range(num_videos_per_prompt)],
        )
        image_batched = pipe(**image_batched_inputs).frames
        assert image_batched.shape == (num_videos_per_prompt, *self.output_shape)
        assert torch.isfinite(image_batched).all()
        torch.testing.assert_close(image_batched, expected_image, atol=1e-2, rtol=1e-2)

        # Video conditioning (single latent frame) with num_videos_per_prompt > 1 and generator list
        video = [PIL.Image.new("RGB", (32, 32), color=(i * 40, 80, 160)) for i in range(3)]
        video_singles = []
        for idx in range(num_videos_per_prompt):
            inputs = self.get_dummy_inputs()
            inputs.update(video=video, num_latent_conditional_frames=1, generator=self.get_generator(idx))
            video_singles.append(pipe(**inputs).frames[0])
        expected_video = torch.stack(video_singles)

        video_batched_inputs = self.get_dummy_inputs()
        video_batched_inputs.update(
            video=video,
            num_latent_conditional_frames=1,
            num_videos_per_prompt=num_videos_per_prompt,
            generator=[self.get_generator(i) for i in range(num_videos_per_prompt)],
        )
        video_batched = pipe(**video_batched_inputs).frames
        assert video_batched.shape == (num_videos_per_prompt, *self.output_shape)
        assert torch.isfinite(video_batched).all()
        torch.testing.assert_close(video_batched, expected_video, atol=1e-2, rtol=1e-2)

        # Video conditioning (2 latent conditional frames) with num_videos_per_prompt > 1 and generator list
        video_5 = [PIL.Image.new("RGB", (32, 32), color=(i * 40, 80, 160)) for i in range(5)]
        video_5_singles = []
        for idx in range(num_videos_per_prompt):
            inputs = self.get_dummy_inputs()
            inputs.update(
                video=video_5,
                num_frames=5,
                num_latent_conditional_frames=2,
                generator=self.get_generator(idx),
            )
            video_5_singles.append(pipe(**inputs).frames[0])
        expected_video_5 = torch.stack(video_5_singles)

        video_5_batched_inputs = self.get_dummy_inputs()
        video_5_batched_inputs.update(
            video=video_5,
            num_frames=5,
            num_latent_conditional_frames=2,
            num_videos_per_prompt=num_videos_per_prompt,
            generator=[self.get_generator(i) for i in range(num_videos_per_prompt)],
        )
        video_5_batched = pipe(**video_5_batched_inputs).frames
        assert video_5_batched.shape == (num_videos_per_prompt, 5, 3, 32, 32)
        assert torch.isfinite(video_5_batched).all()
        torch.testing.assert_close(video_5_batched, expected_video_5, atol=1e-2, rtol=1e-2)

        # Generator list length validation must still reject mismatched lengths
        bad_inputs = self.get_dummy_inputs()
        bad_inputs.update(
            image=image,
            num_videos_per_prompt=num_videos_per_prompt,
            generator=[self.get_generator(0)],
        )
        with pytest.raises(ValueError, match="Make sure the batch size matches the length of the generators"):
            pipe(**bad_inputs)


class TestCosmos2_5_PredictPipelineMemory(Cosmos2_5_PredictPipelineTesterConfig, MemoryTesterMixin):
    """Memory optimization tests (CPU offload, group offload, layerwise casting) for the Cosmos2.5 predict pipeline."""
