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

import gc
import os
import warnings

import pytest
import torch

from diffusers import ZImageTransformer2DModel
from diffusers.loaders.lora_pipeline import ZImageLoraLoaderMixin
from diffusers.utils.torch_utils import randn_tensor

from ...testing_utils import assert_tensors_close, backend_empty_cache, torch_device
from ..testing_utils import (
    AutoRoundCompileTesterMixin,
    AutoRoundTesterMixin,
    BaseModelTesterConfig,
    EntroPackConfigMixin,
    EntroPackTesterMixin,
    LoKrTesterMixin,
    LoraTesterMixin,
    MemoryTesterMixin,
    ModelTesterMixin,
    SingleFileTesterMixin,
    TorchCompileTesterMixin,
    TrainingTesterMixin,
)
from ..testing_utils.lokr import check_lokr_deltas, make_lokr_factors


# Z-Image requires torch.use_deterministic_algorithms(False) due to complex64 RoPE operations
# Cannot use enable_full_determinism() which sets it to True
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
torch.use_deterministic_algorithms(False)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
if hasattr(torch.backends, "cuda"):
    torch.backends.cuda.matmul.allow_tf32 = False


def _concat_list_output(output):
    """Model output `sample` is a list of tensors. Concatenate them for comparison."""
    return torch.cat([t.flatten() for t in output])


class ZImageTransformerTesterConfig(BaseModelTesterConfig):
    @property
    def model_class(self):
        return ZImageTransformer2DModel

    @property
    def output_shape(self) -> tuple[int, ...]:
        return (4, 32, 32)

    @property
    def input_shape(self) -> tuple[int, ...]:
        return (4, 32, 32)

    @property
    def model_split_percents(self) -> list:
        return [0.9, 0.9, 0.9]

    @property
    def main_input_name(self) -> str:
        return "x"

    @property
    def generator(self):
        return torch.Generator("cpu").manual_seed(0)

    def get_init_dict(self):
        return {
            "all_patch_size": (2,),
            "all_f_patch_size": (1,),
            "in_channels": 16,
            "dim": 16,
            "n_layers": 1,
            "n_refiner_layers": 1,
            "n_heads": 1,
            "n_kv_heads": 2,
            "qk_norm": True,
            "cap_feat_dim": 16,
            "rope_theta": 256.0,
            "t_scale": 1000.0,
            "axes_dims": [8, 4, 4],
            "axes_lens": [256, 32, 32],
        }

    def get_dummy_inputs(self) -> dict[str, torch.Tensor | list]:
        batch_size = 1
        num_channels = 16
        embedding_dim = 16
        sequence_length = 16
        height = 16
        width = 16

        hidden_states = [
            randn_tensor((num_channels, 1, height, width), generator=self.generator, device=torch_device)
            for _ in range(batch_size)
        ]
        encoder_hidden_states = [
            randn_tensor((sequence_length, embedding_dim), generator=self.generator, device=torch_device)
            for _ in range(batch_size)
        ]
        timestep = torch.tensor([0.0]).to(torch_device)

        return {"x": hidden_states, "cap_feats": encoder_hidden_states, "t": timestep}


class TestZImageTransformer(ZImageTransformerTesterConfig, ModelTesterMixin):
    """Core model tests for Z-Image Transformer."""

    @torch.no_grad()
    def test_determinism(self, atol=1e-5, rtol=0):
        model = self.model_class(**self.get_init_dict())
        model.to(torch_device)
        model.eval()

        inputs_dict = self.get_dummy_inputs()
        first = _concat_list_output(model(**inputs_dict, return_dict=False)[0])
        second = _concat_list_output(model(**inputs_dict, return_dict=False)[0])

        mask = ~(torch.isnan(first) | torch.isnan(second))
        assert_tensors_close(
            first[mask], second[mask], atol=atol, rtol=rtol, msg="Model outputs are not deterministic"
        )

    @pytest.mark.skip("Model output `sample` is a list of tensors, not a single tensor.")
    def test_outputs_equivalence(self, atol=1e-5, rtol=0):
        pass

    @pytest.mark.skip(
        "`t_embedder.mlp.0` is a single 256x1024 Linear — `TimestepEmbedder` hardcodes `mid_size=1024`, so it is 1.0 MB "
        "of this 1.1 MB test model. `get_balanced_memory` hands device 0 about half the model, the Linear does not fit "
        "there, and so `device_map='auto'` puts the whole model on one device and the map never spans both GPUs. "
        "`test_cpu_offload` covers split placement instead."
    )
    def test_model_parallelism(self, base_model_output, tmp_path, atol=1e-5, rtol=0):
        pass

    @torch.no_grad()
    def test_real_rope_env_var(self, monkeypatch):
        init_dict = self.get_init_dict()
        inputs = self.get_dummy_inputs()
        pos_ids = torch.zeros((4, len(init_dict["axes_dims"])), dtype=torch.int32, device=torch_device)

        monkeypatch.delenv("DIFFUSERS_USE_REAL_ROPE", raising=False)
        torch.manual_seed(0)
        model = self.model_class(**init_dict).to(torch_device).eval()
        assert model.rope_embedder(pos_ids).is_complex()
        out_complex = _concat_list_output(model(**inputs, return_dict=False)[0])

        monkeypatch.setenv("DIFFUSERS_USE_REAL_ROPE", "1")
        assert not model.rope_embedder(pos_ids).is_complex()
        out_real = _concat_list_output(model(**inputs, return_dict=False)[0])
        torch.testing.assert_close(out_real, out_complex, atol=1e-5, rtol=1e-5)

        torch.manual_seed(0)
        model_fresh = self.model_class(**init_dict).to(torch_device).eval()
        assert not model_fresh.rope_embedder(pos_ids).is_complex()
        out_real_fresh = _concat_list_output(model_fresh(**inputs, return_dict=False)[0])
        torch.testing.assert_close(out_real_fresh, out_complex, atol=1e-5, rtol=1e-5)

    @pytest.mark.skipif(not hasattr(torch, "compile"), reason="torch.compile is unavailable")
    @torch.no_grad()
    def test_real_rope_torch_compile_no_complex_warning(self, monkeypatch):
        monkeypatch.setenv("DIFFUSERS_USE_REAL_ROPE", "1")
        torch._dynamo.reset()

        model = self.model_class(**self.get_init_dict()).to(torch_device).eval()
        inputs = self.get_dummy_inputs()
        out_eager = _concat_list_output(model(**inputs, return_dict=False)[0])

        compiled = torch.compile(model)
        with (
            torch._inductor.utils.fresh_inductor_cache(),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            out_compiled = _concat_list_output(compiled(**inputs, return_dict=False)[0])

        complex_warnings = [str(w.message) for w in caught if "complex" in str(w.message).lower()]
        assert not complex_warnings, f"Unexpected complex-op warnings under torch.compile: {complex_warnings}"
        torch.testing.assert_close(out_compiled, out_eager, atol=1e-4, rtol=1e-4)


class TestZImageTransformerMemory(ZImageTransformerTesterConfig, MemoryTesterMixin):
    """Memory optimization tests for Z-Image Transformer."""

    @pytest.mark.skip(
        "Ensure `x_pad_token` and `cap_pad_token` are cast to the same dtype as the destination tensor before they are assigned to the padding indices."
    )
    def test_layerwise_casting_training(self):
        pass


class TestZImageTransformerTraining(ZImageTransformerTesterConfig, TrainingTesterMixin):
    """Training tests for Z-Image Transformer."""

    def test_gradient_checkpointing_is_applied(self):
        super().test_gradient_checkpointing_is_applied(expected_set={"ZImageTransformer2DModel"})

    @pytest.mark.skip("Test is not supported for handling main inputs that are lists.")
    def test_training(self):
        pass

    @pytest.mark.skip("Test is not supported for handling main inputs that are lists.")
    def test_training_with_ema(self):
        pass

    @pytest.mark.skip("Model output `sample` is a list of tensors; mixed-precision training computes MSE loss on it.")
    def test_mixed_precision_training(self):
        pass

    @pytest.mark.skip("Test is not supported for handling main inputs that are lists.")
    def test_gradient_checkpointing_equivalence(self, loss_tolerance=1e-5, param_grad_tol=5e-5, skip=None):
        pass


class TestZImageTransformerLoRA(ZImageTransformerTesterConfig, LoraTesterMixin):
    """LoRA adapter tests for Z-Image Transformer."""


class TestZImageTransformerLoKr(ZImageTransformerTesterConfig, LoKrTesterMixin):
    """LoKr adapter tests for Z-Image Transformer, including the ai-toolkit Z-Image LoKr checkpoint format."""

    @torch.no_grad()
    def test_lokr_ai_toolkit_checkpoint(self):
        # ai-toolkit stores the diffusers module paths under a `diffusion_model.` prefix. Full-matrix factors come with
        # a placeholder alpha, where LoKr applies no scaling; rank-decomposed factors are scaled by `alpha / rank`.
        torch.manual_seed(0)
        model = self.model_class(**self.get_init_dict()).eval().to(torch_device)
        rank = 1
        state_dict, expected_deltas = {}, {}
        for module, factor_rank, alpha in [
            ("layers.0.attention.to_q", None, 9999220736.0),
            ("layers.0.feed_forward.w1", None, 9999220736.0),
            ("layers.0.adaLN_modulation.0", None, 9999220736.0),
            ("layers.0.attention.to_v", rank, 0.5),
        ]:
            linear = model.get_submodule(module)
            factors, delta = make_lokr_factors(linear.out_features, linear.in_features, rank=factor_rank)
            state_dict.update({f"diffusion_model.{module}.{k}": v for k, v in factors.items()})
            state_dict[f"diffusion_model.{module}.alpha"] = torch.tensor(alpha)
            expected_deltas[module] = delta if factor_rank is None else (alpha / rank) * delta

        converted = ZImageLoraLoaderMixin.lora_state_dict(state_dict)
        assert all(k.startswith("transformer.") and ".lokr_" in k for k in converted)
        model.load_lora_adapter(converted, prefix="transformer", adapter_name="default")

        check_lokr_deltas(model, expected_deltas)


# TODO: Add pretrained_model_name_or_path once a tiny Z-Image model is available on the Hub
# class TestZImageTransformerBitsAndBytes(ZImageTransformerTesterConfig, BitsAndBytesTesterMixin):
#     """BitsAndBytes quantization tests for Z-Image Transformer."""


# TODO: Add pretrained_model_name_or_path once a tiny Z-Image model is available on the Hub
# class TestZImageTransformerTorchAo(ZImageTransformerTesterConfig, TorchAoTesterMixin):


class TestZImageTransformerEntroPack(ZImageTransformerTesterConfig, EntroPackTesterMixin):
    """EntroPack quantization tests for Z-Image Transformer."""

    modules_to_not_convert_for_test = ["to_q"]

    @property
    def pretrained_model_name_or_path(self):
        return "DiffSynth-Studio/tiny-random-z-image-transformer"

    @property
    def pretrained_model_kwargs(self):
        return {"subfolder": "transformer"}

    @property
    def torch_dtype(self):
        return torch.bfloat16

    def get_dummy_inputs(self):
        inputs = super().get_dummy_inputs()
        return {
            k: [t.to(self.torch_dtype) for t in v] if isinstance(v, list) else v.to(self.torch_dtype)
            for k, v in inputs.items()
        }

    # Z-Image's forward returns a list of per-sample tensors, while the common quantization helpers
    # assert on a single tensor; override them here to unwrap the list instead of changing the shared helpers.
    @torch.no_grad()
    def _test_quantization_inference(self, config_kwargs):
        model_quantized = self._create_quantized_model(config_kwargs)
        model_quantized.to(torch_device)

        inputs = self.get_dummy_inputs()
        output = model_quantized(**inputs, return_dict=False)[0]
        # Z-Image returns a list of tensors from unpatchify
        output = output[0] if isinstance(output, (list, tuple)) else output

        assert output is not None, "Model output is None"
        assert not torch.isnan(output).any(), "Model output contains NaN"

    @torch.no_grad()
    def _test_quantization_serialization(self, config_kwargs, tmp_path, max_shard_size=None):
        model = self._create_quantized_model(config_kwargs)
        model.to(torch_device)

        inputs = self.get_dummy_inputs()
        expected_output = model(**inputs, return_dict=False)[0]
        expected_output = expected_output[0] if isinstance(expected_output, (list, tuple)) else expected_output
        expected_output = expected_output.detach().cpu()

        if max_shard_size == "auto":
            max_shard_size = max(int(model.get_memory_footprint() // 2), 1)

        save_kwargs = {"safe_serialization": True}
        if max_shard_size is not None:
            save_kwargs["max_shard_size"] = max_shard_size
        model.save_pretrained(str(tmp_path), **save_kwargs)

        del model
        gc.collect()
        backend_empty_cache(torch_device)

        if max_shard_size is not None:
            assert len(list(tmp_path.glob("*.safetensors"))) > 1, "Expected a sharded safe-serialization checkpoint."
            assert any(path.name.endswith(".index.json") for path in tmp_path.iterdir()), (
                "Expected an index file for sharded safe checkpoint."
            )

        model_loaded = self.model_class.from_pretrained(str(tmp_path), device_map=str(torch_device))

        output = model_loaded(**inputs, return_dict=False)[0]
        output = output[0] if isinstance(output, (list, tuple)) else output
        assert_tensors_close(output.detach().cpu(), expected_output, rtol=1e-3, atol=1e-3)

    @torch.no_grad()
    def _test_dequantize(self, config_kwargs):
        model = self._create_quantized_model(config_kwargs)
        model.to(torch_device)

        model.dequantize()

        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                assert not self._is_module_quantized(module, config_kwargs), (
                    f"Module {name} is still quantized after dequantize()"
                )

        inputs = self.get_dummy_inputs()
        output = model(**inputs, return_dict=False)[0]
        output = output[0] if isinstance(output, (list, tuple)) else output
        assert output is not None, "Model output is None after dequantization"
        assert not torch.isnan(output).any(), "Model output contains NaN after dequantization"

    def test_entropack_modules_to_not_convert(self):
        modules_to_exclude = self.modules_to_not_convert_for_test
        config_kwargs = {
            **EntroPackConfigMixin.ENTROPACK_CONFIGS["default"],
            "modules_to_not_convert": modules_to_exclude,
        }
        model = self._create_quantized_model(config_kwargs)
        found_excluded = False
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear) and any(excluded in name for excluded in modules_to_exclude):
                found_excluded = True
                assert not self._is_module_quantized(module), f"Module {name} should not be quantized"
        assert found_excluded, f"No linear layers found in excluded modules: {modules_to_exclude}"
        with torch.no_grad():
            output = model(**self.get_dummy_inputs(), return_dict=False)[0]
        output = output[0] if isinstance(output, (list, tuple)) else output
        assert output is not None, "Model output is None"
        assert not torch.isnan(output).any(), "Model output contains NaN"


class TestZImageTransformerCompile(ZImageTransformerTesterConfig, TorchCompileTesterMixin):
    """Torch compile tests for Z-Image Transformer."""

    @property
    def different_shapes_for_compilation(self):
        return [(4, 4), (4, 8), (8, 8)]

    def get_dummy_inputs(self, height: int = 16, width: int = 16) -> dict[str, torch.Tensor | list]:
        batch_size = 1
        num_channels = 16
        embedding_dim = 16
        sequence_length = 16

        hidden_states = [
            randn_tensor((num_channels, 1, height, width), generator=self.generator, device=torch_device)
            for _ in range(batch_size)
        ]
        encoder_hidden_states = [
            randn_tensor((sequence_length, embedding_dim), generator=self.generator, device=torch_device)
            for _ in range(batch_size)
        ]
        timestep = torch.tensor([0.0]).to(torch_device)

        return {"x": hidden_states, "cap_feats": encoder_hidden_states, "t": timestep}

    @pytest.mark.skip(
        "The repeated block in this model is ZImageTransformerBlock, which is used for noise_refiner, context_refiner, and layers. The inputs recorded for the block would vary during compilation and full compilation with fullgraph=True would trigger recompilation at least thrice."
    )
    def test_torch_compile_recompilation_and_graph_break(self):
        pass

    def test_torch_compile_repeated_blocks(self):
        # ZImageTransformerBlock is reused by noise_refiner (modulated), context_refiner (unmodulated), and the
        # main layers (modulated, different sequence length), so the shared block forward compiles three times.
        super().test_torch_compile_repeated_blocks(recompile_limit=3)

    @pytest.mark.skip("Fullgraph AoT is broken")
    def test_compile_works_with_aot(self, tmp_path):
        pass

    @pytest.mark.skip("Fullgraph is broken")
    def test_compile_on_different_shapes(self):
        pass


class ZImageTransformerAutoRoundTesterConfig:
    """Configuration class for Z-Image Transformer AutoRound quantization tests."""

    @property
    def model_class(self):
        return ZImageTransformer2DModel

    @property
    def pretrained_model_name_or_path(self):
        return "INCModel/Z-Image-tiny-for-testing"

    @property
    def quantized_model_name_or_path(self):
        return "INCModel/Z-Image-tiny-for-testing-W4A16-AutoRound"

    @property
    def pretrained_model_kwargs(self):
        return {"subfolder": "transformer"}

    def get_dummy_inputs(self):
        batch_size = 1
        in_channels = 16
        cap_feat_dim = 512
        height = width = 8
        frames = 1
        seq_len = 16

        torch.manual_seed(0)
        x = [
            torch.randn((in_channels, frames, height, width)).to(torch_device, dtype=torch.bfloat16)
            for _ in range(batch_size)
        ]
        cap_feats = [
            torch.randn((seq_len, cap_feat_dim)).to(torch_device, dtype=torch.bfloat16) for _ in range(batch_size)
        ]
        t = torch.tensor([0.5]).to(torch_device, dtype=torch.bfloat16)

        return {"x": x, "cap_feats": cap_feats, "t": t}


class TestZImageTransformerAutoRound(ZImageTransformerAutoRoundTesterConfig, AutoRoundTesterMixin):
    """AutoRound quantization tests for Z-Image Transformer."""

    @torch.no_grad()
    def _test_quantization_inference(self, config_kwargs):
        model_quantized = self._create_quantized_model(config_kwargs)
        model_quantized.to(torch_device)

        inputs = self.get_dummy_inputs()
        output = model_quantized(**inputs, return_dict=False)[0]
        # Z-Image returns a list of tensors from unpatchify
        output = output[0] if isinstance(output, (list, tuple)) else output

        assert output is not None, "Model output is None"
        assert not torch.isnan(output).any(), "Model output contains NaN"

    @torch.no_grad()
    def _test_quantization_device_map(self, config_kwargs):
        model = self._create_quantized_model(config_kwargs, device_map="auto")

        assert hasattr(model, "hf_device_map"), "Model should have hf_device_map attribute"
        assert model.hf_device_map is not None, "hf_device_map should not be None"

        inputs = self.get_dummy_inputs()
        output = model(**inputs, return_dict=False)[0]
        # Z-Image returns a list of tensors from unpatchify
        output = output[0] if isinstance(output, (list, tuple)) else output
        assert output is not None, "Model output is None"
        assert not torch.isnan(output).any(), "Model output contains NaN"


class TestZImageTransformerAutoRoundCompile(ZImageTransformerAutoRoundTesterConfig, AutoRoundCompileTesterMixin):
    """AutoRound quantization + torch.compile tests for Z-Image Transformer."""

    @torch.no_grad()
    def _test_torch_compile(self, config_kwargs, fullgraph=True, error_on_recompile=True):
        model = self._create_quantized_model(config_kwargs)
        model.to(torch_device)
        model.eval()

        model = torch.compile(model, fullgraph=fullgraph)

        with torch._dynamo.config.patch(error_on_recompile=error_on_recompile):
            inputs = self.get_dummy_inputs()
            output = model(**inputs, return_dict=False)[0]
            # Z-Image returns a list of tensors from unpatchify
            output = output[0] if isinstance(output, (list, tuple)) else output
            assert output is not None, "Model output is None"
            assert not torch.isnan(output).any(), "Model output contains NaN"

    @torch.no_grad()
    def _test_torch_compile_with_group_offload(self, config_kwargs, use_stream=False):
        import pytest

        torch._dynamo.config.cache_size_limit = 1000

        model = self._create_quantized_model(config_kwargs)
        model.eval()

        if not hasattr(model, "enable_group_offload"):
            pytest.skip("Model does not support group offloading")

        group_offload_kwargs = {
            "onload_device": torch.device(torch_device),
            "offload_device": torch.device("cpu"),
            "offload_type": "leaf_level",
            "use_stream": use_stream,
        }
        model.enable_group_offload(**group_offload_kwargs)
        model = torch.compile(model)

        inputs = self.get_dummy_inputs()
        output = model(**inputs, return_dict=False)[0]
        # Z-Image returns a list of tensors from unpatchify
        output = output[0] if isinstance(output, (list, tuple)) else output
        assert output is not None, "Model output is None"
        assert not torch.isnan(output).any(), "Model output contains NaN"


class TestZImageTransformer2DSingleFile(ZImageTransformerTesterConfig, SingleFileTesterMixin):
    @property
    def ckpt_path(self):
        return "https://huggingface.co/Comfy-Org/z_image_turbo/blob/main/split_files/diffusion_models/z_image_turbo_bf16.safetensors"

    @property
    def pretrained_model_name_or_path(self):
        return "Tongyi-MAI/Z-Image-Turbo"

    @property
    def pretrained_model_kwargs(self):
        return {"subfolder": "transformer"}
