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
from torch.nn.attention.flex_attention import create_mask

from diffusers import QwenImage21Transformer2DModel
from diffusers.models.transformers.transformer_qwenimage21 import (
    QwenImage21AttnProcessor,
    QwenImage21FlexAttnProcessor,
    QwenImage21Rope,
    build_qwenimage21_block_causal_mask,
)
from diffusers.utils.torch_utils import randn_tensor

from ...testing_utils import enable_full_determinism, torch_device
from ..testing_utils import (
    AttentionTesterMixin,
    BaseModelTesterConfig,
    ComfyTesterMixin,
    MemoryTesterMixin,
    ModelTesterMixin,
    SingleFileTesterMixin,
    TaylorSeerCacheTesterMixin,
    TensorParallelNeuronTesterMixin,
    TensorParallelTesterMixin,
    TorchCompileTesterMixin,
    TrainingTesterMixin,
)


enable_full_determinism()


class QwenImage21TransformerTesterConfig(BaseModelTesterConfig):
    @property
    def model_class(self):
        return QwenImage21Transformer2DModel

    @property
    def output_shape(self) -> tuple[int, int]:
        return (8, 4)

    @property
    def input_shape(self) -> tuple[int, int]:
        return (4, 4)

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
        # `attention_head_dim` is 16 because flex_attention requires a head dim of at least 16, and
        # `axes_dims_rope` must sum to it.
        return {
            "patch_size": 1,
            "in_channels": 4,
            "out_channels": 4,
            "num_layers": 2,
            "attention_head_dim": 16,
            "num_attention_heads": 2,
            "context_in_dim": 8,
            "mlp_ratio": 2,
            "axes_dims_rope": (4, 6, 6),
        }

    def get_dummy_inputs(self, batch_size: int = 1, device=torch_device) -> dict[str, torch.Tensor]:
        text_len, target_height, target_width = 4, 2, 2
        target_tokens = target_height * target_width

        hidden_states = randn_tensor((batch_size, target_tokens, 4), generator=self.generator, device=device)
        encoder_hidden_states = randn_tensor((batch_size, text_len, 8), generator=self.generator, device=device)
        encoder_hidden_states_mask = torch.ones((batch_size, text_len), device=device, dtype=torch.long)
        # One vision slot per 2x2 group of target latents, appended after the text tokens.
        img_mask = torch.zeros((batch_size, text_len + target_tokens // 4), device=device, dtype=torch.bool)
        img_mask[:, text_len:] = True

        return {
            "hidden_states": hidden_states,
            "encoder_hidden_states": encoder_hidden_states,
            "encoder_hidden_states_mask": encoder_hidden_states_mask,
            "timestep": torch.tensor([1.0], device=device).expand(batch_size),
            "img_shapes": [[(1, target_height, target_width)]] * batch_size,
            "img_mask": img_mask,
        }


class TestQwenImage21Transformer(QwenImage21TransformerTesterConfig, ModelTesterMixin):
    @pytest.mark.skip(
        reason="The block-causal BlockMask's mask_mod closes over per-token id tensors bound to one device. "
        "`BlockMask.to()` relocates the mask's own index tensors but not those captures, so sharding a single "
        "forward across devices mixes them. Same limitation as AnyFlowFARTransformer3DModel."
    )
    def test_model_parallelism(self):
        pass

    def test_kv_cache_matches_full_forward(self):
        """
        Decoding from a cache prefilled at a different timestep must match a full forward. This only holds because
        `causal_condition` modulates text and condition-image tokens from t=0, making their activations independent of
        the denoising step.
        """
        inputs = self.get_dummy_inputs()
        target_tokens = inputs["hidden_states"].shape[1]

        from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

        torch.manual_seed(0)
        init_dict = self.get_init_dict()
        model = self.model_class(**init_dict).to(torch_device).eval()
        kv_cache = QwenImage21KVCache(init_dict["num_layers"])

        prefill_inputs = dict(inputs, timestep=torch.tensor([0.9], device=torch_device))
        decode_inputs = dict(inputs, timestep=torch.tensor([0.4], device=torch_device))
        with torch.no_grad():
            model(**prefill_inputs, kv_cache=kv_cache, kv_cache_mode="extract", return_dict=False)
            decoded = model(**decode_inputs, kv_cache=kv_cache, kv_cache_mode="cached", return_dict=False)[0]
            reference = model(**decode_inputs, return_dict=False)[0]

        assert decoded.shape[1] == target_tokens
        torch.testing.assert_close(decoded, reference[:, -target_tokens:], atol=2e-5, rtol=2e-5)

    def test_kv_cache_owns_its_memory(self):
        """
        The cached prefix must own its storage. At batch size 1 the prefix slice already counts as contiguous, so
        storing `key[:, :prefix].contiguous()` hands the cache a view that pins the whole prefill K/V — 8 GiB at
        2048² — for every step of the denoising loop.
        """
        from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

        init_dict = self.get_init_dict()
        model = self.model_class(**init_dict).to(torch_device).eval()
        kv_cache = QwenImage21KVCache(init_dict["num_layers"])
        with torch.no_grad():
            model(**self.get_dummy_inputs(batch_size=1), kv_cache=kv_cache, kv_cache_mode="extract")

        for index in range(init_dict["num_layers"]):
            for cached in kv_cache.get_layer(index).get():
                assert cached.untyped_storage().nbytes() == cached.numel() * cached.element_size(), (
                    f"layer {index} cached a view into the full prefill K/V instead of a copy"
                )

    def test_kv_cache_requires_causal_condition(self):
        from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

        init_dict = dict(self.get_init_dict(), causal_condition=False)
        model = self.model_class(**init_dict).to(torch_device).eval()
        kv_cache = QwenImage21KVCache(init_dict["num_layers"])
        with pytest.raises(ValueError, match="causal_condition"):
            model(**self.get_dummy_inputs(), kv_cache=kv_cache, kv_cache_mode="extract")

    @pytest.mark.parametrize("pad_prompt", [False, True])
    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_sdpa_processor_matches_flex(self, pad_prompt, batch_size):
        # both processors implement the same block-causal attention: prefill and decode must agree, with and
        # without right-padded text
        from diffusers.models.transformers.transformer_qwenimage21 import (
            QwenImage21AttnProcessor,
            QwenImage21FlexAttnProcessor,
            QwenImage21KVCache,
        )

        init_dict = self.get_init_dict()
        model = self.model_class(**init_dict).to(torch_device).eval()
        inputs = self.get_dummy_inputs(batch_size=batch_size)
        if pad_prompt:
            inputs["encoder_hidden_states_mask"][:, -1] = 0

        outputs = {}
        for processor_cls in (QwenImage21FlexAttnProcessor, QwenImage21AttnProcessor):
            model.set_attn_processor(processor_cls())
            kv_cache = QwenImage21KVCache(init_dict["num_layers"])
            with torch.no_grad():
                prefill = model(**inputs, kv_cache=kv_cache, kv_cache_mode="extract", return_dict=False)[0]
                decode = model(**inputs, kv_cache=kv_cache, kv_cache_mode="cached", return_dict=False)[0]
            outputs[processor_cls] = (prefill[:, -decode.shape[1] :], decode)

        (flex_prefill, flex_decode), (sdpa_prefill, sdpa_decode) = outputs.values()
        assert torch.allclose(flex_prefill, sdpa_prefill, atol=1e-5)
        assert torch.allclose(flex_decode, sdpa_decode, atol=1e-5)

    @pytest.mark.parametrize("processor_name", ["QwenImage21FlexAttnProcessor", "QwenImage21AttnProcessor"])
    def test_attention_backend_applies_to_decode_only(self, processor_name):
        """
        `set_attention_backend` configures the cached decode steps. The prefill picks its own path from the installed
        processor, so setting a non-flex backend must not change or reject it.
        """
        import diffusers.models.transformers.transformer_qwenimage21 as transformer_module
        from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

        init_dict = self.get_init_dict()
        inputs = self.get_dummy_inputs()
        outputs = []
        for backend in (None, "native"):
            torch.manual_seed(0)
            model = self.model_class(**init_dict).to(torch_device).eval()
            model.set_attn_processor(getattr(transformer_module, processor_name)())
            if backend is not None:
                model.set_attention_backend(backend)
            kv_cache = QwenImage21KVCache(init_dict["num_layers"])
            with torch.no_grad():
                model(**inputs, kv_cache=kv_cache, kv_cache_mode="extract", return_dict=False)
                outputs.append(model(**inputs, kv_cache=kv_cache, kv_cache_mode="cached", return_dict=False)[0])

        torch.testing.assert_close(outputs[0], outputs[1])

    @pytest.mark.parametrize("processor_cls", [QwenImage21AttnProcessor, QwenImage21FlexAttnProcessor])
    def test_torch_compile_fullgraph(self, processor_cls):
        torch.manual_seed(0)
        model = self.model_class(**self.get_init_dict()).to(torch_device).eval()
        model.set_attn_processor(processor_cls())

        # Interleaved text, condition image, text, target image with a padded text token.
        batch_size = 1
        img_shapes = [[(1, 2, 2), (1, 2, 2)]]
        img_mask = torch.tensor([[False, False, True, False, False, True]], device=torch_device)
        inputs = {
            "hidden_states": randn_tensor((batch_size, 8, 4), generator=self.generator, device=torch_device),
            "encoder_hidden_states": randn_tensor((batch_size, 5, 8), generator=self.generator, device=torch_device),
            "encoder_hidden_states_mask": torch.tensor([[1, 1, 1, 1, 0]], device=torch_device, dtype=torch.long),
            "timestep": torch.tensor([0.7], device=torch_device),
            "img_shapes": img_shapes,
            "img_mask": img_mask,
        }

        torch.compiler.reset()
        try:
            compiled = torch.compile(model, backend="eager", fullgraph=True)
            with torch.no_grad(), torch._dynamo.config.patch(error_on_recompile=True):
                compiled_out_1 = compiled(**inputs, return_dict=False)[0]
                compiled_out_2 = compiled(**inputs, return_dict=False)[0]
        finally:
            torch.compiler.reset()

        with torch.no_grad():
            eager_out = model(**inputs, return_dict=False)[0]

        torch.testing.assert_close(compiled_out_1, eager_out, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(compiled_out_2, eager_out, atol=1e-5, rtol=1e-5)


class TestQwenImage21Rope:
    """Correctness and `torch.compile(fullgraph=True)` checks for 3-axis interleaved text/image RoPE."""

    @pytest.mark.parametrize(
        "img_shapes, mask_list, expected_frame, expected_height, expected_width",
        [
            # Single image with leading text
            (
                [(1, 2, 2)],
                [False, False, True, True, True, True],
                [0, 1, 2, 2, 2, 2],
                [0, 1, -1, -1, 0, 0],
                [0, 1, -1, 0, -1, 0],
            ),
            # Interleaved text, odd non-square condition image, text, target image, trailing text
            (
                [(1, 3, 2), (1, 2, 2)],
                [False, True, True, True, True, True, True, False, False, True, True, True, True, False],
                [0, 1, 1, 1, 1, 1, 1, 4, 5, 6, 6, 6, 6, 8],
                [0, -2, -2, -1, -1, 0, 0, 4, 5, -1, -1, 0, 0, 8],
                [0, -1, 0, -1, 0, -1, 0, 4, 5, -1, 0, -1, 0, 8],
            ),
            # Adjacent condition images with no text between them
            (
                [(1, 2, 2), (1, 1, 3)],
                [False, True, True, True, True, True, True, True, False],
                [0, 1, 1, 1, 1, 3, 3, 3, 6],
                [0, -1, -1, 0, 0, -1, -1, -1, 6],
                [0, -1, 0, -1, 0, -2, -1, 0, 6],
            ),
            # All-text (no image tokens)
            (
                [],
                [False, False, False, False],
                [0, 1, 2, 3],
                [0, 1, 2, 3],
                [0, 1, 2, 3],
            ),
            # All-image (no text tokens)
            (
                [(1, 2, 2)],
                [True, True, True, True],
                [0, 0, 0, 0],
                [-1, -1, 0, 0],
                [-1, 0, -1, 0],
            ),
        ],
    )
    def test_interleaved_positions(self, img_shapes, mask_list, expected_frame, expected_height, expected_width):
        device = torch.device("cpu")
        rope = QwenImage21Rope(theta=10000, axes_dim=[4, 6, 6])
        image_pad_mask = torch.tensor(mask_list, dtype=torch.bool, device=device)

        got = rope(img_shapes, image_pad_mask, device=device)
        expected = torch.cat(
            [
                rope.freqs[0][torch.tensor(expected_frame, dtype=torch.long, device=device)],
                rope.freqs[1][torch.tensor(expected_height, dtype=torch.long, device=device)],
                rope.freqs[2][torch.tensor(expected_width, dtype=torch.long, device=device)],
            ],
            dim=-1,
        )
        torch.testing.assert_close(got, expected, atol=0, rtol=0)

    def test_torch_compile_fullgraph(self):
        device = torch.device("cpu")
        rope = QwenImage21Rope(theta=10000, axes_dim=[4, 6, 6])
        cases = [
            ([(1, 2, 2), (1, 3, 2)], [False] * 3 + [True] * 4 + [False] * 2 + [True] * 6 + [False]),
            ([], [False] * 6),
            ([(1, 2, 2), (1, 2, 2)], [True] * 8),
        ]

        torch.compiler.reset()
        try:
            compiled_rope = torch.compile(rope, backend="eager", fullgraph=True)
            for img_shapes, mask_list in cases:
                mask = torch.tensor(mask_list, dtype=torch.bool, device=device)
                eager_out = rope(img_shapes, mask, device=device)
                compiled_out = compiled_rope(img_shapes, mask, device=device)
                torch.testing.assert_close(compiled_out, eager_out, atol=0, rtol=0)
        finally:
            torch.compiler.reset()


class TestQwenImage21BlockCausalMask:
    """
    The mask is `(q_idx >= kv_idx) or same_image_block`: causal over the joint sequence, bidirectional inside each
    image block. Verified elementwise, since a wrong mask degrades quality silently rather than raising.
    """

    def _layout(self):
        # text, two *adjacent* condition images, text, target image.
        img_shapes = [(1, 2, 2), (1, 2, 2), (1, 4, 4)]
        vlm_mask = torch.tensor([False] * 3 + [True, True] + [False, False] + [True] * 4)
        image_pad_mask = torch.repeat_interleave(vlm_mask, torch.where(vlm_mask, 4, 1))
        return img_shapes, image_pad_mask

    def _dense_mask(self, image_ids, key_valid=None, batch_size=1):
        block_mask = build_qwenimage21_block_causal_mask(image_ids, key_valid, batch_size, torch.device("cpu"))
        padded = block_mask.shape[-1]
        seq_len = image_ids.shape[0]
        dense = create_mask(block_mask.mask_mod, batch_size, 1, padded, padded, device=torch.device("cpu"))
        return dense[:, 0, :seq_len, :seq_len]

    def test_block_ids_keep_adjacent_condition_images_separate(self):
        img_shapes, image_pad_mask = self._layout()
        image_ids, target_token_mask = QwenImage21Transformer2DModel.build_token_metadata(image_pad_mask, img_shapes)

        assert int(image_ids.max()) + 1 == 3, "two adjacent condition images must not merge into one block"
        assert (image_ids[~image_pad_mask] == -1).all(), "text tokens must carry no block id"
        target_len = img_shapes[-1][1] * img_shapes[-1][2]
        assert int(target_token_mask.sum()) == target_len
        assert target_token_mask[-target_len:].all()

    def test_block_ids_reject_inconsistent_shapes(self):
        img_shapes, image_pad_mask = self._layout()
        with pytest.raises(ValueError, match="image tokens"):
            QwenImage21Transformer2DModel.build_token_metadata(image_pad_mask, img_shapes[:-1])

    def test_mask_is_causal_across_text_and_full_within_images(self):
        img_shapes, image_pad_mask = self._layout()
        image_ids, _ = QwenImage21Transformer2DModel.build_token_metadata(image_pad_mask, img_shapes)
        mask = self._dense_mask(image_ids)[0]

        query = torch.arange(mask.shape[0]).view(-1, 1)
        key = torch.arange(mask.shape[0]).view(1, -1)
        same_block = (image_ids.view(-1, 1) == image_ids.view(1, -1)) & (image_ids.view(-1, 1) >= 0)
        expected = (query >= key) | same_block
        torch.testing.assert_close(mask, expected)

        text = (~image_pad_mask).nonzero(as_tuple=True)[0]
        assert (mask[text][:, text] == (text.view(-1, 1) >= text.view(1, -1))).all()

        first = (image_ids == 0).nonzero(as_tuple=True)[0]
        second = (image_ids == 1).nonzero(as_tuple=True)[0]
        assert mask[first][:, first].all() and mask[second][:, second].all()
        assert not mask[first][:, second].any(), "an image block must not see a later block"
        assert mask[second][:, first].all(), "a later block must see an earlier one"

    def test_padded_text_is_never_attended(self):
        img_shapes, image_pad_mask = self._layout()
        image_ids, _ = QwenImage21Transformer2DModel.build_token_metadata(image_pad_mask, img_shapes)

        key_valid = torch.ones(1, image_ids.shape[0], dtype=torch.bool)
        key_valid[0, 1] = False
        mask = self._dense_mask(image_ids, key_valid)[0]

        assert not mask[:, 1].any(), "a padded position must never be attended as a key"
        assert mask[1].any(), "a padded position must keep at least one key so its row is not fully masked"


class TestQwenImage21TransformerMemory(QwenImage21TransformerTesterConfig, MemoryTesterMixin):
    pass


class TestQwenImage21TransformerTraining(QwenImage21TransformerTesterConfig, TrainingTesterMixin):
    def test_gradient_checkpointing_is_applied(self):
        expected_set = {"QwenImage21Transformer2DModel"}
        super().test_gradient_checkpointing_is_applied(expected_set=expected_set)


class TestQwenImage21TransformerAttention(QwenImage21TransformerTesterConfig, AttentionTesterMixin):
    pass


class TestQwenImage21TransformerCompile(QwenImage21TransformerTesterConfig, TorchCompileTesterMixin):
    pass


class TestQwenImage21TransformerTaylorSeerCache(QwenImage21TransformerTesterConfig, TaylorSeerCacheTesterMixin):
    """TaylorSeerCache tests for QwenImage 2.1 Transformer."""

    def _run_denoising_loop(self, model, step_inputs, use_kv_cache):
        from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

        # Mirrors `QwenImage21Pipeline`: the first step prefills the cache, later steps only recompute the target.
        kv_cache = QwenImage21KVCache(self.get_init_dict()["num_layers"]) if use_kv_cache else None
        outputs = []
        with torch.no_grad(), model.cache_context("cond"):
            for index, inputs in enumerate(step_inputs):
                kv_cache_mode = ("extract" if index == 0 else "cached") if use_kv_cache else None
                output = model(**inputs, kv_cache=kv_cache, kv_cache_mode=kv_cache_mode, return_dict=False)[0]
                outputs.append(output[:, -inputs["hidden_states"].shape[1] :])
        return outputs

    @pytest.mark.parametrize("use_lite_mode", [False, True])
    def test_taylorseer_cache_with_kv_cache(self, use_lite_mode):
        """
        With the KV cache, the hooked modules see prefix + target tokens on the prefill step and target tokens only
        afterwards. TaylorSeer must restart its expansion on the shape change instead of differencing the two, and
        still predict the same target tokens as a loop that recomputes the full sequence every step.
        """
        from diffusers import TaylorSeerCacheConfig

        num_steps = 8
        base_inputs = self.get_dummy_inputs()
        generator = torch.Generator("cpu").manual_seed(0)
        step_inputs = [
            dict(
                base_inputs,
                hidden_states=randn_tensor(
                    base_inputs["hidden_states"].shape, generator=generator, device=torch_device
                ),
                timestep=torch.tensor([1.0 - index / num_steps], device=torch_device),
            )
            for index in range(num_steps)
        ]

        torch.manual_seed(0)
        model = self.model_class(**self.get_init_dict()).to(torch_device).eval()
        uncached = self._run_denoising_loop(model, step_inputs, use_kv_cache=False)

        # Steps 0-2 compute fully, so the first cached steps refresh the factors before step 3 is predicted.
        model.enable_cache(
            TaylorSeerCacheConfig(
                cache_interval=3,
                disable_cache_before_step=3,
                max_order=1,
                taylor_factors_dtype=torch.float32,
                use_lite_mode=use_lite_mode,
            )
        )
        with_kv_cache = self._run_denoising_loop(model, step_inputs, use_kv_cache=True)
        model._reset_stateful_cache()
        without_kv_cache = self._run_denoising_loop(model, step_inputs, use_kv_cache=False)
        model.disable_cache()

        for step, (cached, reference) in enumerate(zip(with_kv_cache, without_kv_cache)):
            assert cached.shape == reference.shape
            torch.testing.assert_close(cached, reference, atol=2e-5, rtol=2e-5, msg=f"step {step} diverged")

        # The prediction steps must actually be approximated, otherwise the comparison above proves nothing.
        assert not torch.allclose(with_kv_cache[3], uncached[3], atol=1e-5)


class TestQwenImage21TransformerSingleFile(QwenImage21TransformerTesterConfig, SingleFileTesterMixin):
    @property
    def ckpt_path(self):
        return "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/diffusion_models/qwen_image_2.1_bf16.safetensors"

    @property
    def pretrained_model_name_or_path(self):
        return "Qwen/Qwen-Image-2.1"

    @property
    def pretrained_model_kwargs(self):
        return {"subfolder": "transformer"}

    @property
    def torch_dtype(self):
        return torch.bfloat16


class TestQwenImage21TransformerTensorParallel(QwenImage21TransformerTesterConfig, TensorParallelTesterMixin):
    """Tensor Parallel inference tests for QwenImage 2.1 Transformer (CUDA/XPU multi-accelerator)."""


class TestQwenImage21TransformerTensorParallelNeuron(
    QwenImage21TransformerTesterConfig, TensorParallelNeuronTesterMixin
):
    """Tensor Parallel inference test for QwenImage 2.1 Transformer on AWS Neuron."""


class TestQwenImage21TransformerComfy(QwenImage21TransformerTesterConfig, ComfyTesterMixin):
    @property
    def comfy_filename(self):
        return "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/diffusion_models/qwen_image_2.1_int8_convrot.safetensors"

    @property
    def torch_dtype(self):
        return torch.bfloat16

    def get_dummy_inputs(self):
        batch_size = 1
        text_len, target_height, target_width = 32, 16, 16
        target_tokens = target_height * target_width

        hidden_states = randn_tensor(
            (batch_size, target_tokens, 64), generator=self.generator, device=torch_device, dtype=self.torch_dtype
        )
        encoder_hidden_states = randn_tensor(
            (batch_size, text_len, 4096), generator=self.generator, device=torch_device, dtype=self.torch_dtype
        )
        encoder_hidden_states_mask = torch.ones((batch_size, text_len), device=torch_device, dtype=torch.long)
        img_mask = torch.zeros((batch_size, text_len + target_tokens // 4), device=torch_device, dtype=torch.bool)
        img_mask[:, text_len:] = True

        return {
            "hidden_states": hidden_states,
            "encoder_hidden_states": encoder_hidden_states,
            "encoder_hidden_states_mask": encoder_hidden_states_mask,
            "timestep": torch.tensor([1.0], device=torch_device, dtype=self.torch_dtype).expand(batch_size),
            "img_shapes": [[(1, target_height, target_width)]] * batch_size,
            "img_mask": img_mask,
        }
