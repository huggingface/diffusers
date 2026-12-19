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

import pytest
import torch
import torch.nn.functional as F

from diffusers import MiniMaxH3Transformer3DModel
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3AttnProcessor, MiniMaxH3TransformerOutput
from diffusers.utils.torch_utils import randn_tensor

from ...testing_utils import enable_full_determinism, torch_device
from ..testing_utils import (
    AttentionTesterMixin,
    BaseModelTesterConfig,
    ComfyTesterMixin,
    ContextAndTensorParallelTesterMixin,
    ContextParallelTesterMixin,
    LoraTesterMixin,
    MemoryTesterMixin,
    ModelTesterMixin,
    SingleFileTesterMixin,
    TensorParallelNeuronTesterMixin,
    TensorParallelTesterMixin,
    TorchCompileTesterMixin,
    TrainingTesterMixin,
)


enable_full_determinism()


# The packed layout the dummy inputs describe: a text block, then the audio rows, then the target video rows, which
# is the layout `MiniMaxH3Blocks` builds.
NUM_TEXT_TOKENS = 4
NUM_AUDIO_TOKENS = 6
NUM_VIDEO_TOKENS = 8


class MiniMaxH3TransformerTesterConfig(BaseModelTesterConfig):
    @property
    def model_class(self):
        return MiniMaxH3Transformer3DModel

    @property
    def main_input_name(self) -> str:
        return "hidden_states"

    @property
    def input_shape(self) -> tuple[int, int]:
        return (NUM_VIDEO_TOKENS, 16)

    @property
    def output_shape(self) -> tuple[int, int]:
        return (NUM_VIDEO_TOKENS, 16)

    @property
    def generator(self):
        return torch.Generator("cpu").manual_seed(0)

    def get_init_dict(self) -> dict:
        # `num_attention_heads * attention_head_dim` (32) is deliberately different from `hidden_size` (24), as it is
        # in the released checkpoint, and `2 * 3 * rope_freq_dim` (12) is smaller than `attention_head_dim` so the
        # partial-rotary path is exercised rather than aliased away.
        return {
            "num_attention_heads": 2,
            "attention_head_dim": 16,
            "hidden_size": 24,
            "num_layers": 2,
            "num_refiner_layers": 2,
            "ffn_dim": 32,
            "in_channels": 4,
            "audio_in_channels": 6,
            "patch_size": (1, 2, 2),
            "text_dim": 8,
            "freq_dim": 8,
            "time_embed_hidden_dim": 24,
            "time_embed_dim": 16,
            "rope_freq_dim": 2,
        }

    def get_packed_layout(self, num_video_tokens: int = NUM_VIDEO_TOKENS, device: str | torch.device = None) -> dict:
        r"""
        Build the structural arguments of one packed sequence.

        The transformer does not build the layout itself: the caller orders the rows, tags every row with its
        modality and its noise level, and hands over the `(t, h, w)` grid plus the three index tensors. The layout
        here mirrors what the pipelines pack, with two distinct timesteps so the `(timestep, modality)` AdaLN table
        is addressed on more than one row.

        `device` defaults to the test device; the Neuron TP spec asks for CPU because its worker builds the model on
        CPU and moves it only after sharding.
        """
        device = torch_device if device is None else device
        sequence_length = NUM_TEXT_TOKENS + NUM_AUDIO_TOKENS + num_video_tokens
        text_indices = torch.arange(NUM_TEXT_TOKENS, device=device)
        audio_indices = torch.arange(NUM_TEXT_TOKENS, NUM_TEXT_TOKENS + NUM_AUDIO_TOKENS, device=device)
        video_indices = torch.arange(NUM_TEXT_TOKENS + NUM_AUDIO_TOKENS, sequence_length, device=device)

        # 0 = video, 1 = text, 2 = audio.
        token_tags = torch.empty(sequence_length, dtype=torch.long, device=device)
        token_tags[text_indices] = 1
        token_tags[audio_indices] = 2
        token_tags[video_indices] = 0

        # The conditioning-free rows share the video timestep; the audio rows step down their own schedule.
        timestep_indices = torch.zeros(sequence_length, dtype=torch.long, device=device)
        timestep_indices[audio_indices] = 1

        position_ids = torch.zeros(sequence_length, 3, dtype=torch.float32, device=device)
        position_ids[:, 0] = torch.arange(sequence_length, dtype=torch.float32, device=device)
        position_ids[video_indices, 1] = torch.arange(num_video_tokens, dtype=torch.float32, device=device) % 4
        position_ids[video_indices, 2] = torch.arange(num_video_tokens, dtype=torch.float32, device=device) % 2

        return {
            "timestep": torch.tensor([0.7, 0.3], device=device),
            "timestep_indices": timestep_indices,
            "token_tags": token_tags,
            "position_ids": position_ids,
            "video_indices": video_indices,
            "audio_indices": audio_indices,
            "text_indices": text_indices,
        }

    def get_dummy_inputs(
        self, num_video_tokens: int = NUM_VIDEO_TOKENS, batch_size: int = 2, device: str | torch.device = None
    ) -> dict:
        device = torch_device if device is None else device
        generator = self.generator
        init_dict = self.get_init_dict()
        patch_size = init_dict["patch_size"]
        video_patch_dim = init_dict["in_channels"] * patch_size[0] * patch_size[1] * patch_size[2]

        return {
            "hidden_states": randn_tensor(
                (batch_size, num_video_tokens, video_patch_dim), generator=generator, device=device
            ),
            "audio_hidden_states": randn_tensor(
                (batch_size, NUM_AUDIO_TOKENS, init_dict["audio_in_channels"]),
                generator=generator,
                device=device,
            ),
            "encoder_hidden_states": randn_tensor(
                (batch_size, NUM_TEXT_TOKENS, init_dict["text_dim"]), generator=generator, device=device
            ),
            **self.get_packed_layout(num_video_tokens, device=device),
        }


class TestMiniMaxH3Transformer(MiniMaxH3TransformerTesterConfig, ModelTesterMixin):
    """Core model tests for the MiniMax-H3 transformer."""

    def test_output_format(self):
        model = self.model_class(**self.get_init_dict()).to(torch_device).eval()

        with torch.no_grad():
            output = model(**self.get_dummy_inputs())
            output_tuple = model(**self.get_dummy_inputs(), return_dict=False)

        assert isinstance(output, MiniMaxH3TransformerOutput)
        assert output.sample.shape == (2, NUM_VIDEO_TOKENS, self.output_shape[-1])
        assert output.audio_sample.shape == (2, NUM_AUDIO_TOKENS, self.get_init_dict()["audio_in_channels"])
        torch.testing.assert_close(output.sample, output_tuple[0])
        torch.testing.assert_close(output.audio_sample, output_tuple[1])

    @pytest.mark.parametrize("gradient_checkpointing", [False, True])
    @pytest.mark.parametrize("processor_mask_key", ["attention_mask", "packed_key_mask"])
    def test_padded_attention_mask_preserves_outputs_and_gradients(self, gradient_checkpointing, processor_mask_key):
        model = self.model_class(**self.get_init_dict()).to(torch_device)
        if gradient_checkpointing:
            model.enable_gradient_checkpointing()
        if processor_mask_key == "packed_key_mask":

            class PackedMaskProcessor(MiniMaxH3AttnProcessor):
                def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None, *, packed_key_mask=None):
                    return super().__call__(attn, hidden_states, rotary_emb, packed_key_mask)

            for block in model.transformer_blocks:
                block.attn.set_processor(PackedMaskProcessor())

        inputs = self.get_dummy_inputs(batch_size=1)
        sequence_length = inputs["position_ids"].shape[0]
        padded_inputs = dict(inputs)
        padded_inputs["position_ids"] = F.pad(inputs["position_ids"], (0, 0, 0, 2))
        padded_inputs["token_tags"] = F.pad(inputs["token_tags"], (0, 2), value=1)
        padded_inputs["timestep_indices"] = F.pad(inputs["timestep_indices"], (0, 2))
        attention_mask = torch.zeros((1, 1, 1, sequence_length + 2), device=torch_device, dtype=torch.bool)
        attention_mask[..., :sequence_length] = True

        expected = model(**inputs)
        (expected.sample.square().mean() + expected.audio_sample.square().mean()).backward()
        expected_grads = [p.grad.clone() if p.grad is not None else None for p in model.parameters()]
        model.zero_grad(set_to_none=True)

        attention_kwargs = {processor_mask_key: attention_mask, "scale": 1.0}
        actual = model(**padded_inputs, attention_kwargs=attention_kwargs)
        assert attention_kwargs[processor_mask_key] is attention_mask
        assert attention_kwargs["scale"] == 1.0
        (actual.sample.square().mean() + actual.audio_sample.square().mean()).backward()
        torch.testing.assert_close(actual.sample, expected.sample)
        torch.testing.assert_close(actual.audio_sample, expected.audio_sample)
        for param, grad in zip(model.parameters(), expected_grads):
            if grad is not None:
                torch.testing.assert_close(param.grad, grad)

        with torch.no_grad():
            unmasked = model(**padded_inputs)
        assert (unmasked.sample - expected.sample).abs().max() > 1e-4

    def test_legacy_attention_mask_still_works(self):
        model = self.model_class(**self.get_init_dict()).to(torch_device).eval()
        block = model.transformer_blocks[0]
        hidden_states = torch.randn(1, 4, model.config.hidden_size, device=torch_device)
        temb = torch.randn(1, model.config.time_embed_dim, device=torch_device)
        adaln_indices = torch.zeros(4, dtype=torch.long, device=torch_device)
        rotary_emb = model.rope(torch.zeros(4, 3, device=torch_device))
        attention_mask = torch.tensor([True, True, True, False], device=torch_device)[None, None, None, :]

        for module, args in (
            (block, (hidden_states, temb, adaln_indices, rotary_emb)),
            (block.attn, (hidden_states, rotary_emb)),
        ):
            with torch.no_grad():
                expected = module(*args, attention_kwargs={"attention_mask": attention_mask})
                with pytest.warns(FutureWarning, match=r"Pass `attention_mask` in `attention_kwargs`") as caught:
                    actual = module(*args, attention_mask)
            assert len(caught) == 1
            torch.testing.assert_close(actual, expected)


class TestMiniMaxH3TransformerMemory(MiniMaxH3TransformerTesterConfig, MemoryTesterMixin):
    """Memory optimization tests for the MiniMax-H3 transformer."""


class TestMiniMaxH3TransformerTraining(MiniMaxH3TransformerTesterConfig, TrainingTesterMixin):
    """Training tests for the MiniMax-H3 transformer."""

    def test_gradient_checkpointing_is_applied(self):
        super().test_gradient_checkpointing_is_applied(
            expected_set={"MiniMaxH3Transformer3DModel", "MiniMaxH3TokenRefiner"}
        )


class TestMiniMaxH3TransformerAttention(MiniMaxH3TransformerTesterConfig, AttentionTesterMixin):
    """Attention processor tests for the MiniMax-H3 transformer."""


class TestMiniMaxH3TransformerTorchCompile(MiniMaxH3TransformerTesterConfig, TorchCompileTesterMixin):
    """Torch compile tests for the MiniMax-H3 transformer."""


class TestMiniMaxH3TransformerContextAndTensorParallel(
    MiniMaxH3TransformerTesterConfig, ContextAndTensorParallelTesterMixin
):
    def get_init_dict(self):
        return {**super().get_init_dict(), "num_attention_heads": 8}

    def get_dummy_inputs(self, batch_size=1, device="cpu"):
        # Four text, six audio, and ten video tokens split evenly across two or four CP ranks.
        return super().get_dummy_inputs(num_video_tokens=10, batch_size=batch_size, device=device)


class TestMiniMaxH3TransformerContextParallel(MiniMaxH3TransformerTesterConfig, ContextParallelTesterMixin):
    """Context parallel inference tests for the MiniMax-H3 transformer."""


class TestMiniMaxH3TransformerLoRA(MiniMaxH3TransformerTesterConfig, LoraTesterMixin):
    """LoRA tests for the MiniMax-H3 transformer."""


class TestMiniMaxH3TransformerSingleFile(MiniMaxH3TransformerTesterConfig, SingleFileTesterMixin):
    @property
    def ckpt_path(self):
        return (
            "https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_fl2va_bf16.safetensors"
        )

    @property
    def pretrained_model_name_or_path(self):
        return "MiniMaxAI/MiniMax-H3"

    @property
    def pretrained_model_kwargs(self):
        return {"subfolder": "transformer"}


class TestMiniMaxH3TransformerTensorParallel(MiniMaxH3TransformerTesterConfig, TensorParallelTesterMixin):
    """Tensor Parallel inference tests for the MiniMax-H3 transformer (CUDA/XPU multi-accelerator)."""


class TestMiniMaxH3TransformerTensorParallelNeuron(MiniMaxH3TransformerTesterConfig, TensorParallelNeuronTesterMixin):
    """Tensor Parallel inference test for the MiniMax-H3 transformer on AWS Neuron."""


class TestMiniMaxH3TransformerComfy(MiniMaxH3TransformerTesterConfig, ComfyTesterMixin):
    @property
    def comfy_filename(self):
        return "https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors"

    def get_init_dict(self) -> dict:
        return {"patch_size": [1, 2, 2], "in_channels": 24, "audio_in_channels": 32, "text_dim": 5120}

    def get_dummy_inputs(self):
        inputs = super().get_dummy_inputs(batch_size=1)
        for name in ("hidden_states", "audio_hidden_states", "encoder_hidden_states"):
            inputs[name] = inputs[name].to(torch.bfloat16)
        return inputs
