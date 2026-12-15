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

import warnings

import pytest
import torch

from diffusers import QwenImageTransformer2DModel
from diffusers.models.transformers.transformer_qwenimage import compute_text_seq_len_from_mask
from diffusers.utils.torch_utils import randn_tensor

from ...testing_utils import enable_full_determinism, torch_device
from ..testing_utils import (
    AttentionBackendTesterMixin,
    AttentionTesterMixin,
    BaseModelTesterConfig,
    BitsAndBytesTesterMixin,
    ContextAndTensorParallelTesterMixin,
    ContextParallelAttentionBackendsTesterMixin,
    ContextParallelTesterMixin,
    LoraHotSwappingForModelTesterMixin,
    LoraTesterMixin,
    MemoryTesterMixin,
    ModelTesterMixin,
    TensorParallelNeuronTesterMixin,
    TensorParallelTesterMixin,
    TensorParallelTPUTesterMixin,
    TorchAoTesterMixin,
    TorchCompileTesterMixin,
    TrainingTesterMixin,
)


enable_full_determinism()


class QwenImageTransformerTesterConfig(BaseModelTesterConfig):
    @property
    def model_class(self):
        return QwenImageTransformer2DModel

    @property
    def output_shape(self) -> tuple[int, int]:
        return (16, 16)

    @property
    def input_shape(self) -> tuple[int, int]:
        return (16, 16)

    @property
    def model_split_percents(self) -> list:
        return [0.7, 0.6, 0.6]

    @property
    def main_input_name(self) -> str:
        return "hidden_states"

    @property
    def generator(self):
        return torch.Generator("cpu").manual_seed(0)

    def get_init_dict(self) -> dict[str, int | list[int]]:
        return {
            "patch_size": 2,
            "in_channels": 16,
            "out_channels": 4,
            "num_layers": 2,
            "attention_head_dim": 16,
            "num_attention_heads": 4,
            "joint_attention_dim": 16,
            "guidance_embeds": False,
            "axes_dims_rope": (8, 4, 4),
        }

    def get_dummy_inputs(self, batch_size: int = 1, device=torch_device) -> dict[str, torch.Tensor]:
        num_latent_channels = embedding_dim = 16
        height = width = 4
        sequence_length = 8
        vae_scale_factor = 4

        hidden_states = randn_tensor(
            (batch_size, height * width, num_latent_channels), generator=self.generator, device=device
        )
        encoder_hidden_states = randn_tensor(
            (batch_size, sequence_length, embedding_dim), generator=self.generator, device=device
        )
        encoder_hidden_states_mask = torch.ones((batch_size, sequence_length)).to(device, torch.long)
        timestep = torch.tensor([1.0]).to(device).expand(batch_size)
        orig_height = height * 2 * vae_scale_factor
        orig_width = width * 2 * vae_scale_factor
        img_shapes = [(1, orig_height // vae_scale_factor // 2, orig_width // vae_scale_factor // 2)] * batch_size

        return {
            "hidden_states": hidden_states,
            "encoder_hidden_states": encoder_hidden_states,
            "encoder_hidden_states_mask": encoder_hidden_states_mask,
            "timestep": timestep,
            "img_shapes": img_shapes,
        }


class TestQwenImageTransformer(QwenImageTransformerTesterConfig, ModelTesterMixin):
    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_infers_text_seq_len_from_mask(self, batch_size):
        init_dict = self.get_init_dict()
        inputs = self.get_dummy_inputs(batch_size=batch_size)
        model = self.model_class(**init_dict).to(torch_device)

        encoder_hidden_states_mask = inputs["encoder_hidden_states_mask"].clone()
        encoder_hidden_states_mask[:, 2:] = 0

        rope_text_seq_len, per_sample_len, normalized_mask = compute_text_seq_len_from_mask(
            inputs["encoder_hidden_states"], encoder_hidden_states_mask
        )

        assert isinstance(rope_text_seq_len, int)
        assert isinstance(per_sample_len, torch.Tensor)
        assert int(per_sample_len.max().item()) == 2
        assert normalized_mask.dtype == torch.bool
        assert normalized_mask.sum().item() == 2 * batch_size
        assert rope_text_seq_len >= inputs["encoder_hidden_states"].shape[1]

        inputs["encoder_hidden_states_mask"] = normalized_mask
        with torch.no_grad():
            output = model(**inputs)
        assert output.sample.shape[1] == inputs["hidden_states"].shape[1]

        encoder_hidden_states_mask2 = inputs["encoder_hidden_states_mask"].clone()
        encoder_hidden_states_mask2[:, :3] = 0
        encoder_hidden_states_mask2[:, 3:] = 1

        rope_text_seq_len2, per_sample_len2, normalized_mask2 = compute_text_seq_len_from_mask(
            inputs["encoder_hidden_states"], encoder_hidden_states_mask2
        )

        assert int(per_sample_len2.max().item()) == 8
        assert normalized_mask2.sum().item() == 5 * batch_size

        rope_text_seq_len_none, per_sample_len_none, normalized_mask_none = compute_text_seq_len_from_mask(
            inputs["encoder_hidden_states"], None
        )
        assert rope_text_seq_len_none == inputs["encoder_hidden_states"].shape[1]
        assert isinstance(rope_text_seq_len_none, int)
        assert per_sample_len_none is None
        assert normalized_mask_none is None

    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_non_contiguous_attention_mask(self, batch_size):
        init_dict = self.get_init_dict()
        inputs = self.get_dummy_inputs(batch_size=batch_size)
        model = self.model_class(**init_dict).to(torch_device)

        encoder_hidden_states_mask = inputs["encoder_hidden_states_mask"].clone()
        encoder_hidden_states_mask[:, 1] = 0
        encoder_hidden_states_mask[:, 3] = 0
        encoder_hidden_states_mask[:, 5:] = 0

        inferred_rope_len, per_sample_len, normalized_mask = compute_text_seq_len_from_mask(
            inputs["encoder_hidden_states"], encoder_hidden_states_mask
        )
        assert int(per_sample_len.max().item()) == 5
        assert inferred_rope_len == inputs["encoder_hidden_states"].shape[1]
        assert isinstance(inferred_rope_len, int)
        assert normalized_mask.dtype == torch.bool

        inputs["encoder_hidden_states_mask"] = normalized_mask

        with torch.no_grad():
            output = model(**inputs)

        assert output.sample.shape[1] == inputs["hidden_states"].shape[1]

    def test_layered_model_with_mask(self):
        init_dict = {
            "patch_size": 2,
            "in_channels": 16,
            "out_channels": 4,
            "num_layers": 2,
            "attention_head_dim": 16,
            "num_attention_heads": 4,
            "joint_attention_dim": 16,
            "axes_dims_rope": (8, 4, 4),
            "use_layer3d_rope": True,
            "use_additional_t_cond": True,
        }

        model = self.model_class(**init_dict).to(torch_device)

        from diffusers.models.transformers.transformer_qwenimage import QwenEmbedLayer3DRope

        assert isinstance(model.pos_embed, QwenEmbedLayer3DRope)

        batch_size = 1
        text_seq_len = 8
        img_h, img_w = 4, 4
        layers = 4

        hidden_states = torch.randn(batch_size, (layers + 1) * img_h * img_w, 16).to(torch_device)
        encoder_hidden_states = torch.randn(batch_size, text_seq_len, 16).to(torch_device)

        encoder_hidden_states_mask = torch.ones(batch_size, text_seq_len).to(torch_device)
        encoder_hidden_states_mask[0, 5:] = 0

        timestep = torch.tensor([1.0]).to(torch_device)

        addition_t_cond = torch.tensor([0], dtype=torch.long).to(torch_device)

        img_shapes = [
            [
                (1, img_h, img_w),
                (1, img_h, img_w),
                (1, img_h, img_w),
                (1, img_h, img_w),
                (1, img_h, img_w),
            ]
        ]

        with torch.no_grad():
            output = model(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                encoder_hidden_states_mask=encoder_hidden_states_mask,
                timestep=timestep,
                img_shapes=img_shapes,
                additional_t_cond=addition_t_cond,
            )

        assert output.sample.shape[1] == hidden_states.shape[1]

    @torch.no_grad()
    def test_real_rope_env_var(self, monkeypatch):
        init_dict = self.get_init_dict()
        inputs = self.get_dummy_inputs()

        monkeypatch.delenv("DIFFUSERS_USE_REAL_ROPE", raising=False)
        torch.manual_seed(0)
        model = self.model_class(**init_dict).to(torch_device).eval()
        assert model.pos_embed.pos_freqs.is_complex()
        img_freqs, txt_freqs = model.pos_embed(
            inputs["img_shapes"], max_txt_seq_len=inputs["encoder_hidden_states"].shape[1], device=torch_device
        )
        assert img_freqs.is_complex() and txt_freqs.is_complex()
        out_complex = model(**inputs).sample

        monkeypatch.setenv("DIFFUSERS_USE_REAL_ROPE", "1")
        img_freqs_real, txt_freqs_real = model.pos_embed(
            inputs["img_shapes"], max_txt_seq_len=inputs["encoder_hidden_states"].shape[1], device=torch_device
        )
        assert not img_freqs_real.is_complex() and not txt_freqs_real.is_complex()
        out_real = model(**inputs).sample
        torch.testing.assert_close(out_real, out_complex, atol=1e-5, rtol=1e-5)

        torch.manual_seed(0)
        model_fresh = self.model_class(**init_dict).to(torch_device).eval()
        assert not model_fresh.pos_embed.pos_freqs.is_complex()
        out_real_fresh = model_fresh(**inputs).sample
        torch.testing.assert_close(out_real_fresh, out_complex, atol=1e-5, rtol=1e-5)

    @torch.no_grad()
    def test_layered_real_rope_env_var(self, monkeypatch):
        init_dict = {
            **self.get_init_dict(),
            "use_layer3d_rope": True,
            "use_additional_t_cond": True,
        }
        batch_size, text_seq_len, img_h, img_w = 1, 8, 4, 4
        inputs = {
            "hidden_states": randn_tensor(
                (batch_size, 2 * img_h * img_w, 16), generator=self.generator, device=torch_device
            ),
            "encoder_hidden_states": randn_tensor(
                (batch_size, text_seq_len, 16), generator=self.generator, device=torch_device
            ),
            "encoder_hidden_states_mask": torch.ones((batch_size, text_seq_len), device=torch_device),
            "timestep": torch.tensor([1.0], device=torch_device),
            "img_shapes": [[(1, img_h, img_w), (1, img_h, img_w)]],
            "additional_t_cond": torch.tensor([0], dtype=torch.long, device=torch_device),
        }

        monkeypatch.delenv("DIFFUSERS_USE_REAL_ROPE", raising=False)
        torch.manual_seed(0)
        model = self.model_class(**init_dict).to(torch_device).eval()
        img_freqs, txt_freqs = model.pos_embed(inputs["img_shapes"], max_txt_seq_len=text_seq_len, device=torch_device)
        assert img_freqs.is_complex() and txt_freqs.is_complex()
        out_complex = model(**inputs).sample

        monkeypatch.setenv("DIFFUSERS_USE_REAL_ROPE", "1")
        img_freqs_real, txt_freqs_real = model.pos_embed(
            inputs["img_shapes"], max_txt_seq_len=text_seq_len, device=torch_device
        )
        assert not img_freqs_real.is_complex() and not txt_freqs_real.is_complex()
        out_real = model(**inputs).sample
        torch.testing.assert_close(out_real, out_complex, atol=1e-5, rtol=1e-5)

    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile is unavailable")
    @torch.no_grad()
    def test_real_rope_torch_compile_no_complex_warning(self, monkeypatch):
        monkeypatch.setenv("DIFFUSERS_USE_REAL_ROPE", "1")
        torch._dynamo.reset()

        model = self.model_class(**self.get_init_dict()).to(torch_device).eval()
        inputs = self.get_dummy_inputs()
        out_eager = model(**inputs).sample

        compiled = torch.compile(model, fullgraph=True)
        with (
            torch._inductor.utils.fresh_inductor_cache(),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            out_compiled = compiled(**inputs).sample

        complex_warnings = [str(w.message) for w in caught if "complex" in str(w.message).lower()]
        assert not complex_warnings, f"Unexpected complex-op warnings under torch.compile: {complex_warnings}"
        torch.testing.assert_close(out_compiled, out_eager, atol=1e-4, rtol=1e-4)


class TestQwenImageTransformerMemory(QwenImageTransformerTesterConfig, MemoryTesterMixin):
    """Memory optimization tests for QwenImage Transformer."""


class TestQwenImageTransformerTraining(QwenImageTransformerTesterConfig, TrainingTesterMixin):
    """Training tests for QwenImage Transformer."""

    def test_gradient_checkpointing_is_applied(self):
        expected_set = {"QwenImageTransformer2DModel"}
        super().test_gradient_checkpointing_is_applied(expected_set=expected_set)


class TestQwenImageTransformerAttention(QwenImageTransformerTesterConfig, AttentionTesterMixin):
    """Attention processor tests for QwenImage Transformer."""


class TestQwenImageTransformerAttentionBackend(QwenImageTransformerTesterConfig, AttentionBackendTesterMixin):
    """Attention backend tests for QwenImage Transformer."""

    unsupported_attn_backends = ["flash_hub", "_flash_3_hub", "sage_hub", "sage_blackwell_hub", "comfy_kitchen_sol"]

    def get_dummy_inputs(self, batch_size: int = 2):
        inputs = super().get_dummy_inputs(batch_size=batch_size)
        mask = inputs["encoder_hidden_states_mask"]
        mask[...] = 0
        mask[0, :2] = 1
        mask[1, :6] = 1
        inputs["encoder_hidden_states_mask"] = mask.bool()
        return inputs


class TestQwenImageTransformerContextParallel(QwenImageTransformerTesterConfig, ContextParallelTesterMixin):
    """Context Parallel inference tests for QwenImage Transformer."""

    def get_dummy_inputs(self, batch_size: int = 1) -> dict[str, torch.Tensor]:
        inputs = super().get_dummy_inputs(batch_size=batch_size)
        encoder_hidden_states_mask = inputs["encoder_hidden_states_mask"]
        encoder_hidden_states_mask[:, 1] = 0
        encoder_hidden_states_mask[:, 3] = 0
        encoder_hidden_states_mask[:, 5:] = 0
        inputs["encoder_hidden_states_mask"] = encoder_hidden_states_mask
        return inputs


class TestQwenImageTransformerContextParallelAttnBackends(
    QwenImageTransformerTesterConfig, ContextParallelAttentionBackendsTesterMixin
):
    """Context Parallel inference x attention backends tests for QwenImage Transformer"""

    # QwenImage always passes a joint attention mask (text + image), which flash_hub,
    # _flash_3_hub and the sage hub backends do not support.
    unsupported_attn_backends = ["flash_hub", "_flash_3_hub", "sage_hub", "sage_blackwell_hub"]

    def get_dummy_inputs(self, batch_size: int = 1) -> dict[str, torch.Tensor]:
        inputs = super().get_dummy_inputs(batch_size=batch_size)
        encoder_hidden_states_mask = inputs["encoder_hidden_states_mask"]
        encoder_hidden_states_mask[:, 1] = 0
        encoder_hidden_states_mask[:, 3] = 0
        encoder_hidden_states_mask[:, 5:] = 0
        inputs["encoder_hidden_states_mask"] = encoder_hidden_states_mask
        return inputs


class TestQwenImageTransformerTensorParallel(QwenImageTransformerTesterConfig, TensorParallelTesterMixin):
    """Tensor Parallel inference tests for QwenImage Transformer (CUDA/XPU multi-accelerator)."""


class TestQwenImageTransformerTensorParallelTPU(QwenImageTransformerTesterConfig, TensorParallelTPUTesterMixin):
    """Tensor Parallel inference test for QwenImage Transformer on TPU."""

    def get_init_dict(self):
        # One head per chip.
        return {**super().get_init_dict(), "num_attention_heads": self.tp_world_size}

    def test_tensor_parallel_tpu_inference(self):
        # TPU numerics differ by ~1e-2 between sharded and unsharded QwenImage (~1e-7 on CPU).
        super().test_tensor_parallel_tpu_inference(atol=2e-2, rtol=2e-2)


class TestQwenImageTransformerContextAndTensorParallel(
    QwenImageTransformerTesterConfig, ContextAndTensorParallelTesterMixin
):
    def get_init_dict(self):
        return {**super().get_init_dict(), "num_attention_heads": 8}

    def get_dummy_inputs(self, batch_size: int = 1, device=torch_device) -> dict[str, torch.Tensor]:
        inputs = super().get_dummy_inputs(batch_size=batch_size, device=device)
        mask = inputs["encoder_hidden_states_mask"]
        mask[:, 1:4:2] = 0
        mask[:, 5:] = 0
        return inputs


class TestQwenImageTransformerTensorParallelNeuron(QwenImageTransformerTesterConfig, TensorParallelNeuronTesterMixin):
    """Tensor Parallel inference test for QwenImage Transformer on AWS Neuron."""


class TestQwenImageTransformerLoRA(QwenImageTransformerTesterConfig, LoraTesterMixin):
    """LoRA adapter tests for QwenImage Transformer."""


class TestQwenImageTransformerLoRAHotSwap(QwenImageTransformerTesterConfig, LoraHotSwappingForModelTesterMixin):
    """LoRA hot-swapping tests for QwenImage Transformer."""

    @property
    def different_shapes_for_compilation(self):
        return [(4, 4), (4, 8), (8, 8)]

    def get_dummy_inputs(self, height: int = 4, width: int = 4) -> dict[str, torch.Tensor]:
        batch_size = 1
        num_latent_channels = embedding_dim = 16
        sequence_length = 8
        vae_scale_factor = 4

        hidden_states = randn_tensor(
            (batch_size, height * width, num_latent_channels), generator=self.generator, device=torch_device
        )
        encoder_hidden_states = randn_tensor(
            (batch_size, sequence_length, embedding_dim), generator=self.generator, device=torch_device
        )
        encoder_hidden_states_mask = torch.ones((batch_size, sequence_length)).to(torch_device, torch.long)
        timestep = torch.tensor([1.0]).to(torch_device).expand(batch_size)
        orig_height = height * 2 * vae_scale_factor
        orig_width = width * 2 * vae_scale_factor
        img_shapes = [(1, orig_height // vae_scale_factor // 2, orig_width // vae_scale_factor // 2)] * batch_size

        return {
            "hidden_states": hidden_states,
            "encoder_hidden_states": encoder_hidden_states,
            "encoder_hidden_states_mask": encoder_hidden_states_mask,
            "timestep": timestep,
            "img_shapes": img_shapes,
        }


class TestQwenImageTransformerCompile(QwenImageTransformerTesterConfig, TorchCompileTesterMixin):
    """Torch compile tests for QwenImage Transformer."""

    @property
    def different_shapes_for_compilation(self):
        return [(4, 4), (4, 8), (8, 8)]

    def get_dummy_inputs(self, height: int = 4, width: int = 4) -> dict[str, torch.Tensor]:
        batch_size = 1
        num_latent_channels = embedding_dim = 16
        sequence_length = 8
        vae_scale_factor = 4

        hidden_states = randn_tensor(
            (batch_size, height * width, num_latent_channels), generator=self.generator, device=torch_device
        )
        encoder_hidden_states = randn_tensor(
            (batch_size, sequence_length, embedding_dim), generator=self.generator, device=torch_device
        )
        encoder_hidden_states_mask = torch.ones((batch_size, sequence_length)).to(torch_device, torch.long)
        timestep = torch.tensor([1.0]).to(torch_device).expand(batch_size)
        orig_height = height * 2 * vae_scale_factor
        orig_width = width * 2 * vae_scale_factor
        img_shapes = [(1, orig_height // vae_scale_factor // 2, orig_width // vae_scale_factor // 2)] * batch_size

        return {
            "hidden_states": hidden_states,
            "encoder_hidden_states": encoder_hidden_states,
            "encoder_hidden_states_mask": encoder_hidden_states_mask,
            "timestep": timestep,
            "img_shapes": img_shapes,
        }

    def test_torch_compile_with_and_without_mask(self):
        init_dict = self.get_init_dict()
        inputs = self.get_dummy_inputs()
        model = self.model_class(**init_dict).to(torch_device)
        model.eval()
        model.compile(mode="default", fullgraph=True)

        inputs_no_mask = inputs.copy()
        inputs_no_mask["encoder_hidden_states_mask"] = None

        with torch.no_grad():
            output_no_mask = model(**inputs_no_mask)

        with (
            torch._inductor.utils.fresh_inductor_cache(),
            torch._dynamo.config.patch(error_on_recompile=True),
            torch.no_grad(),
        ):
            output_no_mask_2 = model(**inputs_no_mask)

        assert output_no_mask.sample.shape[1] == inputs["hidden_states"].shape[1]
        assert output_no_mask_2.sample.shape[1] == inputs["hidden_states"].shape[1]

        inputs_all_ones = inputs.copy()
        assert inputs_all_ones["encoder_hidden_states_mask"].all().item()

        with torch.no_grad():
            output_all_ones = model(**inputs_all_ones)

        with (
            torch._inductor.utils.fresh_inductor_cache(),
            torch._dynamo.config.patch(error_on_recompile=True),
            torch.no_grad(),
        ):
            output_all_ones_2 = model(**inputs_all_ones)

        assert output_all_ones.sample.shape[1] == inputs["hidden_states"].shape[1]
        assert output_all_ones_2.sample.shape[1] == inputs["hidden_states"].shape[1]

        inputs_with_padding = inputs.copy()
        mask_with_padding = inputs["encoder_hidden_states_mask"].clone()
        mask_with_padding[:, 4:] = 0

        inputs_with_padding["encoder_hidden_states_mask"] = mask_with_padding

        with torch.no_grad():
            output_with_padding = model(**inputs_with_padding)

        with (
            torch._inductor.utils.fresh_inductor_cache(),
            torch._dynamo.config.patch(error_on_recompile=True),
            torch.no_grad(),
        ):
            output_with_padding_2 = model(**inputs_with_padding)

        assert output_with_padding.sample.shape[1] == inputs["hidden_states"].shape[1]
        assert output_with_padding_2.sample.shape[1] == inputs["hidden_states"].shape[1]

        assert not torch.allclose(output_no_mask.sample, output_with_padding.sample, atol=1e-3)


class QwenImageTransformerQuantTesterConfig(QwenImageTransformerTesterConfig):
    """Shared config for quantized QwenImage Transformer tests (loads the tiny Hub checkpoint)."""

    @property
    def pretrained_model_name_or_path(self):
        return "hf-internal-testing/tiny-qwenimage-pipe"

    @property
    def pretrained_model_kwargs(self):
        return {"subfolder": "transformer"}

    def get_dummy_inputs(self, batch_size: int = 1) -> dict[str, torch.Tensor]:
        """Override to match the compute dtype the quantizer loads the model in."""
        inputs = super().get_dummy_inputs(batch_size=batch_size)
        return {
            k: v.to(self.torch_dtype) if torch.is_tensor(v) and torch.is_floating_point(v) else v
            for k, v in inputs.items()
        }


class TestQwenImageTransformerBitsAndBytes(QwenImageTransformerQuantTesterConfig, BitsAndBytesTesterMixin):
    """BitsAndBytes quantization tests for QwenImage Transformer."""

    @property
    def torch_dtype(self):
        return torch.float16


class TestQwenImageTransformerTorchAo(QwenImageTransformerQuantTesterConfig, TorchAoTesterMixin):
    """TorchAO quantization tests for QwenImage Transformer."""

    @property
    def torch_dtype(self):
        return torch.bfloat16
