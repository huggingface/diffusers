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

import contextlib
import gc
import logging

import pytest
import safetensors.torch
import torch

from diffusers import AutoencoderKL
from diffusers.hooks import HookRegistry, ModelHook, group_offloading
from diffusers.hooks.group_offloading import (
    _PINNED_MMAP_REGISTRY,
    _STREAM_PINNED_STAGING,
    _PinnedMmapEntry,
    _PinnedMmapRegistry,
)
from diffusers.models import ModelMixin
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.utils import logging as diffusers_logging
from diffusers.utils.import_utils import compare_versions


@contextlib.contextmanager
def _propagate_diffusers_logs():
    # The diffusers root logger sets `propagate = False`, so its records never reach the root
    # logger that pytest's `caplog` fixture hooks into. Temporarily enable propagation so the
    # emitted warnings can be captured, then restore the default.
    diffusers_logging.enable_propagation()
    try:
        yield
    finally:
        diffusers_logging.disable_propagation()


from ..testing_utils import (  # noqa: E402
    backend_empty_cache,
    backend_max_memory_allocated,
    backend_reset_peak_memory_stats,
    require_torch_accelerator,
    torch_device,
)


class DummyBlock(torch.nn.Module):
    def __init__(self, in_features: int, hidden_features: int, out_features: int) -> None:
        super().__init__()

        self.proj_in = torch.nn.Linear(in_features, hidden_features)
        self.activation = torch.nn.ReLU()
        self.proj_out = torch.nn.Linear(hidden_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj_in(x)
        x = self.activation(x)
        x = self.proj_out(x)
        return x


class DummyModel(ModelMixin):
    def __init__(self, in_features: int, hidden_features: int, out_features: int, num_layers: int) -> None:
        super().__init__()

        self.linear_1 = torch.nn.Linear(in_features, hidden_features)
        self.activation = torch.nn.ReLU()
        self.blocks = torch.nn.ModuleList(
            [DummyBlock(hidden_features, hidden_features, hidden_features) for _ in range(num_layers)]
        )
        self.linear_2 = torch.nn.Linear(hidden_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear_1(x)
        x = self.activation(x)
        for block in self.blocks:
            x = block(x)
        x = self.linear_2(x)
        return x


# This model implementation contains one type of block (single_blocks) instantiated before another type of block (double_blocks).
# The invocation order of these blocks, however, is first the double_blocks and then the single_blocks.
# With group offloading implementation before https://github.com/huggingface/diffusers/pull/11375, such a modeling implementation
# would result in a device mismatch error because of the assumptions made by the code. The failure case occurs when using:
#   offload_type="block_level", num_blocks_per_group=2, use_stream=True
# Post the linked PR, the implementation will work as expected.
class DummyModelWithMultipleBlocks(ModelMixin):
    def __init__(
        self, in_features: int, hidden_features: int, out_features: int, num_layers: int, num_single_layers: int
    ) -> None:
        super().__init__()

        self.linear_1 = torch.nn.Linear(in_features, hidden_features)
        self.activation = torch.nn.ReLU()
        self.single_blocks = torch.nn.ModuleList(
            [DummyBlock(hidden_features, hidden_features, hidden_features) for _ in range(num_single_layers)]
        )
        self.double_blocks = torch.nn.ModuleList(
            [DummyBlock(hidden_features, hidden_features, hidden_features) for _ in range(num_layers)]
        )
        self.linear_2 = torch.nn.Linear(hidden_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear_1(x)
        x = self.activation(x)
        for block in self.double_blocks:
            x = block(x)
        for block in self.single_blocks:
            x = block(x)
        x = self.linear_2(x)
        return x


# Test for https://github.com/huggingface/diffusers/pull/12077
class DummyModelWithLayerNorm(ModelMixin):
    def __init__(self, in_features: int, hidden_features: int, out_features: int, num_layers: int) -> None:
        super().__init__()

        self.linear_1 = torch.nn.Linear(in_features, hidden_features)
        self.activation = torch.nn.ReLU()
        self.blocks = torch.nn.ModuleList(
            [DummyBlock(hidden_features, hidden_features, hidden_features) for _ in range(num_layers)]
        )
        self.layer_norm = torch.nn.LayerNorm(hidden_features, elementwise_affine=True)
        self.linear_2 = torch.nn.Linear(hidden_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear_1(x)
        x = self.activation(x)
        for block in self.blocks:
            x = block(x)
        x = self.layer_norm(x)
        x = self.linear_2(x)
        return x


class DummyPipeline(DiffusionPipeline):
    model_cpu_offload_seq = "model"

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()

        self.register_modules(model=model)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        for _ in range(2):
            x = x + 0.1 * self.model(x)
        return x


class LayerOutputTrackerHook(ModelHook):
    def __init__(self):
        super().__init__()
        self.outputs = []

    def post_forward(self, module, output):
        self.outputs.append(output)
        return output


# Model with only standalone computational layers at top level
class DummyModelWithStandaloneLayers(ModelMixin):
    def __init__(self, in_features: int, hidden_features: int, out_features: int) -> None:
        super().__init__()

        self.layer1 = torch.nn.Linear(in_features, hidden_features)
        self.activation = torch.nn.ReLU()
        self.layer2 = torch.nn.Linear(hidden_features, hidden_features)
        self.layer3 = torch.nn.Linear(hidden_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.activation(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x


# Model with deeply nested structure
class DummyModelWithDeeplyNestedBlocks(ModelMixin):
    def __init__(self, in_features: int, hidden_features: int, out_features: int) -> None:
        super().__init__()

        self.input_layer = torch.nn.Linear(in_features, hidden_features)
        self.container = ContainerWithNestedModuleList(hidden_features)
        self.output_layer = torch.nn.Linear(hidden_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_layer(x)
        x = self.container(x)
        x = self.output_layer(x)
        return x


class ContainerWithNestedModuleList(torch.nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()

        # Top-level computational layer
        self.proj_in = torch.nn.Linear(features, features)

        # Nested container with ModuleList
        self.nested_container = NestedContainer(features)

        # Another top-level computational layer
        self.proj_out = torch.nn.Linear(features, features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj_in(x)
        x = self.nested_container(x)
        x = self.proj_out(x)
        return x


class NestedContainer(torch.nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()

        self.blocks = torch.nn.ModuleList([torch.nn.Linear(features, features), torch.nn.Linear(features, features)])
        self.norm = torch.nn.LayerNorm(features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return x


class MixedDtypeBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.half_scale = torch.nn.Parameter(torch.randn(7, dtype=torch.float16))
        self.linear = torch.nn.Linear(7, 7)

    def forward(self, x):
        return self.linear(x) * self.half_scale.float()


class MixedDtypeModel(ModelMixin):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([MixedDtypeBlock() for _ in range(3)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


@require_torch_accelerator
class TestGroupOffload:
    in_features = 64
    hidden_features = 256
    out_features = 64
    num_layers = 4

    def setup_method(self):
        with torch.no_grad():
            self.model = self.get_model()
            self.input = torch.randn((4, self.in_features)).to(torch_device)

    def teardown_method(self):
        del self.model
        del self.input
        gc.collect()
        backend_empty_cache(torch_device)
        backend_reset_peak_memory_stats(torch_device)

    def get_model(self):
        torch.manual_seed(0)
        return DummyModel(
            in_features=self.in_features,
            hidden_features=self.hidden_features,
            out_features=self.out_features,
            num_layers=self.num_layers,
        )

    @pytest.mark.skipif(
        torch.device(torch_device).type not in ["cuda", "xpu"],
        reason="Test requires a CUDA or XPU device.",
    )
    def test_offloading_forward_pass(self):
        @torch.no_grad()
        def run_forward(model):
            gc.collect()
            backend_empty_cache(torch_device)
            backend_reset_peak_memory_stats(torch_device)
            assert all(
                module._diffusers_hook.get_hook("group_offloading") is not None
                for module in model.modules()
                if hasattr(module, "_diffusers_hook")
            )
            model.eval()
            output = model(self.input)[0].cpu()
            max_memory_allocated = backend_max_memory_allocated(torch_device)
            return output, max_memory_allocated

        self.model.to(torch_device)
        output_without_group_offloading, mem_baseline = run_forward(self.model)
        self.model.to("cpu")

        model = self.get_model()
        model.enable_group_offload(torch_device, offload_type="block_level", num_blocks_per_group=3)
        output_with_group_offloading1, mem1 = run_forward(model)

        model = self.get_model()
        model.enable_group_offload(torch_device, offload_type="block_level", num_blocks_per_group=1)
        output_with_group_offloading2, mem2 = run_forward(model)

        model = self.get_model()
        model.enable_group_offload(torch_device, offload_type="block_level", num_blocks_per_group=1, use_stream=True)
        output_with_group_offloading3, mem3 = run_forward(model)

        model = self.get_model()
        model.enable_group_offload(torch_device, offload_type="leaf_level")
        output_with_group_offloading4, mem4 = run_forward(model)

        model = self.get_model()
        model.enable_group_offload(torch_device, offload_type="leaf_level", use_stream=True)
        output_with_group_offloading5, mem5 = run_forward(model)

        # Precision assertions - offloading should not impact the output
        assert torch.allclose(output_without_group_offloading, output_with_group_offloading1, atol=1e-5)
        assert torch.allclose(output_without_group_offloading, output_with_group_offloading2, atol=1e-5)
        assert torch.allclose(output_without_group_offloading, output_with_group_offloading3, atol=1e-5)
        assert torch.allclose(output_without_group_offloading, output_with_group_offloading4, atol=1e-5)
        assert torch.allclose(output_without_group_offloading, output_with_group_offloading5, atol=1e-5)

        # Memory assertions - offloading should reduce memory usage
        assert mem4 <= mem5 < mem2 <= mem3 < mem1 < mem_baseline

    def test_warning_logged_if_group_offloaded_module_moved_to_accelerator(self, caplog):
        if torch.device(torch_device).type not in ["cuda", "xpu"]:
            return
        self.model.enable_group_offload(torch_device, offload_type="block_level", num_blocks_per_group=3)
        with _propagate_diffusers_logs(), caplog.at_level(logging.WARNING, logger="diffusers.models.modeling_utils"):
            self.model.to(torch_device)
        assert f"The module '{self.model.__class__.__name__}' is group offloaded" in caplog.text

    def test_warning_logged_if_group_offloaded_pipe_moved_to_accelerator(self, caplog):
        if torch.device(torch_device).type not in ["cuda", "xpu"]:
            return
        pipe = DummyPipeline(self.model)
        self.model.enable_group_offload(torch_device, offload_type="block_level", num_blocks_per_group=3)
        with (
            _propagate_diffusers_logs(),
            caplog.at_level(logging.WARNING, logger="diffusers.pipelines.pipeline_utils"),
        ):
            pipe.to(torch_device)
        assert f"The module '{self.model.__class__.__name__}' is group offloaded" in caplog.text

    def test_warning_logged_and_block_modules_ignored_for_module_list(self, caplog):
        if torch.device(torch_device).type not in ["cuda", "xpu"]:
            return
        with _propagate_diffusers_logs(), caplog.at_level(logging.WARNING, logger="diffusers.hooks.group_offloading"):
            self.model.enable_group_offload(
                torch_device, offload_type="block_level", num_blocks_per_group=1, block_modules=["blocks"]
            )
        assert "'blocks' in `block_modules` is a `ModuleList`" in caplog.text

        assert HookRegistry.check_if_exists_or_initialize(self.model.blocks).get_hook("group_offloading") is None
        for block in self.model.blocks:
            assert HookRegistry.check_if_exists_or_initialize(block).get_hook("group_offloading") is not None

        model_ref = self.get_model().to(torch_device)
        with torch.no_grad():
            assert torch.allclose(model_ref(self.input), self.model(self.input), atol=1e-5)

    def test_error_raised_if_streams_used_and_no_accelerator_device(self):
        with pytest.raises(ValueError, match="backend implements streams, got `cpu`"):
            self.model.enable_group_offload(
                onload_device=torch.device("cpu"), offload_type="leaf_level", use_stream=True
            )

    @pytest.mark.skipif(hasattr(torch.mps, "Stream"), reason="This PyTorch build exposes MPS streams.")
    def test_error_raised_if_streams_used_and_backend_has_no_streams(self):
        with pytest.raises(ValueError, match="backend implements streams, got `mps`"):
            self.model.enable_group_offload(
                onload_device=torch.device("mps"), offload_type="leaf_level", use_stream=True
            )

    def test_error_raised_if_supports_group_offloading_false(self):
        self.model._supports_group_offloading = False
        with pytest.raises(ValueError, match="does not support group offloading"):
            self.model.enable_group_offload(onload_device=torch.device(torch_device))

    def test_error_raised_if_model_offloading_applied_on_group_offloaded_module(self):
        pipe = DummyPipeline(self.model)
        pipe.model.enable_group_offload(torch_device, offload_type="block_level", num_blocks_per_group=3)
        with pytest.raises(ValueError, match="You are trying to apply model/sequential CPU offloading"):
            pipe.enable_model_cpu_offload()

    def test_error_raised_if_sequential_offloading_applied_on_group_offloaded_module(self):
        pipe = DummyPipeline(self.model)
        pipe.model.enable_group_offload(torch_device, offload_type="block_level", num_blocks_per_group=3)
        with pytest.raises(ValueError, match="You are trying to apply model/sequential CPU offloading"):
            pipe.enable_sequential_cpu_offload()

    def test_error_raised_if_group_offloading_applied_on_model_offloaded_module(self):
        pipe = DummyPipeline(self.model)
        pipe.enable_model_cpu_offload()
        with pytest.raises(ValueError, match="Cannot apply group offloading"):
            pipe.model.enable_group_offload(torch_device, offload_type="block_level", num_blocks_per_group=3)

    def test_error_raised_if_group_offloading_applied_on_sequential_offloaded_module(self):
        pipe = DummyPipeline(self.model)
        pipe.enable_sequential_cpu_offload()
        with pytest.raises(ValueError, match="Cannot apply group offloading"):
            pipe.model.enable_group_offload(torch_device, offload_type="block_level", num_blocks_per_group=3)

    def test_block_level_stream_with_invocation_order_different_from_initialization_order(self):
        if torch.device(torch_device).type not in ["cuda", "xpu"]:
            return

        model = DummyModelWithMultipleBlocks(
            in_features=self.in_features,
            hidden_features=self.hidden_features,
            out_features=self.out_features,
            num_layers=self.num_layers,
            num_single_layers=self.num_layers + 1,
        )
        model.enable_group_offload(torch_device, offload_type="block_level", num_blocks_per_group=1, use_stream=True)

        context = contextlib.nullcontext()
        if compare_versions("diffusers", "<=", "0.33.0"):
            # Will raise a device mismatch RuntimeError mentioning weights are on CPU but input is on device
            context = pytest.raises(RuntimeError, match="Expected all tensors to be on the same device")

        with context:
            model(self.input)

    @pytest.mark.parametrize("offload_type", ["block_level", "leaf_level"])
    def test_block_level_offloading_with_parameter_only_module_group(self, offload_type: str):
        if torch.device(torch_device).type not in ["cuda", "xpu"]:
            return

        def apply_layer_output_tracker_hook(model: DummyModelWithLayerNorm):
            for name, module in model.named_modules():
                registry = HookRegistry.check_if_exists_or_initialize(module)
                hook = LayerOutputTrackerHook()
                registry.register_hook(hook, "layer_output_tracker")

        model_ref = DummyModelWithLayerNorm(128, 256, 128, 2)
        model = DummyModelWithLayerNorm(128, 256, 128, 2)

        model.load_state_dict(model_ref.state_dict(), strict=True)

        model_ref.to(torch_device)
        model.enable_group_offload(torch_device, offload_type=offload_type, num_blocks_per_group=1, use_stream=True)

        apply_layer_output_tracker_hook(model_ref)
        apply_layer_output_tracker_hook(model)

        x = torch.randn(2, 128).to(torch_device)

        out_ref = model_ref(x)
        out = model(x)
        assert torch.allclose(out_ref, out, atol=1e-5), "Outputs do not match."

        num_repeats = 2
        for i in range(num_repeats):
            out_ref = model_ref(x)
            out = model(x)

        assert torch.allclose(out_ref, out, atol=1e-5), "Outputs do not match after multiple invocations."

        for (ref_name, ref_module), (name, module) in zip(model_ref.named_modules(), model.named_modules()):
            assert ref_name == name
            ref_outputs = (
                HookRegistry.check_if_exists_or_initialize(ref_module).get_hook("layer_output_tracker").outputs
            )
            outputs = HookRegistry.check_if_exists_or_initialize(module).get_hook("layer_output_tracker").outputs
            cumulated_absmax = 0.0
            for i in range(len(outputs)):
                diff = ref_outputs[0] - outputs[i]
                absdiff = diff.abs()
                absmax = absdiff.max().item()
                cumulated_absmax += absmax
            assert cumulated_absmax < 1e-5, f"Output differences for {name} exceeded threshold: {cumulated_absmax:.5f}"

    def test_vae_like_model_without_streams(self):
        """Test VAE-like model with block-level offloading but without streams."""
        if torch.device(torch_device).type not in ["cuda", "xpu"]:
            return

        config = self.get_autoencoder_kl_config()
        model = AutoencoderKL(**config)

        model_ref = AutoencoderKL(**config)
        model_ref.load_state_dict(model.state_dict(), strict=True)
        model_ref.to(torch_device)

        model.enable_group_offload(torch_device, offload_type="block_level", num_blocks_per_group=1, use_stream=False)

        x = torch.randn(2, 3, 32, 32).to(torch_device)

        with torch.no_grad():
            out_ref = model_ref(x).sample
            out = model(x).sample

        assert torch.allclose(out_ref, out, atol=1e-5), "Outputs do not match for VAE-like model without streams."

    def test_model_with_only_standalone_layers(self):
        """Test that models with only standalone layers (no ModuleList/Sequential) work with block-level offloading."""
        if torch.device(torch_device).type not in ["cuda", "xpu"]:
            return

        model = DummyModelWithStandaloneLayers(in_features=64, hidden_features=128, out_features=64)

        model_ref = DummyModelWithStandaloneLayers(in_features=64, hidden_features=128, out_features=64)
        model_ref.load_state_dict(model.state_dict(), strict=True)
        model_ref.to(torch_device)

        model.enable_group_offload(torch_device, offload_type="block_level", num_blocks_per_group=1, use_stream=True)

        x = torch.randn(2, 64).to(torch_device)

        with torch.no_grad():
            for i in range(2):
                out_ref = model_ref(x)
                out = model(x)
                assert torch.allclose(out_ref, out, atol=1e-5), (
                    f"Outputs do not match at iteration {i} for model with standalone layers."
                )

    @pytest.mark.parametrize("offload_type", ["block_level", "leaf_level"])
    def test_standalone_conv_layers_with_both_offload_types(self, offload_type: str):
        """Test that standalone Conv2d layers work correctly with both block-level and leaf-level offloading."""
        if torch.device(torch_device).type not in ["cuda", "xpu"]:
            return

        config = self.get_autoencoder_kl_config()
        model = AutoencoderKL(**config)

        model_ref = AutoencoderKL(**config)
        model_ref.load_state_dict(model.state_dict(), strict=True)
        model_ref.to(torch_device)

        model.enable_group_offload(torch_device, offload_type=offload_type, num_blocks_per_group=1, use_stream=True)

        x = torch.randn(2, 3, 32, 32).to(torch_device)

        with torch.no_grad():
            out_ref = model_ref(x).sample
            out = model(x).sample

        assert torch.allclose(out_ref, out, atol=1e-5), (
            f"Outputs do not match for standalone Conv layers with {offload_type}."
        )

    def test_multiple_invocations_with_vae_like_model(self):
        """Test that multiple forward passes work correctly with VAE-like model."""
        if torch.device(torch_device).type not in ["cuda", "xpu"]:
            return

        config = self.get_autoencoder_kl_config()
        model = AutoencoderKL(**config)

        model_ref = AutoencoderKL(**config)
        model_ref.load_state_dict(model.state_dict(), strict=True)
        model_ref.to(torch_device)

        model.enable_group_offload(torch_device, offload_type="block_level", num_blocks_per_group=1, use_stream=True)

        x = torch.randn(2, 3, 32, 32).to(torch_device)

        with torch.no_grad():
            for i in range(2):
                out_ref = model_ref(x).sample
                out = model(x).sample
                assert torch.allclose(out_ref, out, atol=1e-5), f"Outputs do not match at iteration {i}."

    def test_nested_container_parameters_offloading(self):
        """Test that parameters from non-computational layers in nested containers are handled correctly."""
        if torch.device(torch_device).type not in ["cuda", "xpu"]:
            return

        model = DummyModelWithDeeplyNestedBlocks(in_features=64, hidden_features=128, out_features=64)

        model_ref = DummyModelWithDeeplyNestedBlocks(in_features=64, hidden_features=128, out_features=64)
        model_ref.load_state_dict(model.state_dict(), strict=True)
        model_ref.to(torch_device)

        model.enable_group_offload(torch_device, offload_type="block_level", num_blocks_per_group=1, use_stream=True)

        x = torch.randn(2, 64).to(torch_device)

        with torch.no_grad():
            for i in range(2):
                out_ref = model_ref(x)
                out = model(x)
                assert torch.allclose(out_ref, out, atol=1e-5), (
                    f"Outputs do not match at iteration {i} for nested parameters."
                )

    def test_low_cpu_mem_usage_staging_handles_mixed_dtypes_with_odd_sizes(self):
        # An odd number of fp16 elements followed by fp32 tensors must not misalign the fp32 views.
        model = MixedDtypeModel().eval()
        model_ref = MixedDtypeModel().eval()
        model_ref.load_state_dict(model.state_dict())
        model_ref.to(torch_device)
        model.enable_group_offload(
            torch_device,
            offload_type="block_level",
            num_blocks_per_group=1,
            use_stream=True,
            record_stream=True,
            low_cpu_mem_usage=True,
        )
        x = torch.randn(2, 7, device=torch_device)
        with torch.no_grad():
            for _ in range(2):
                assert torch.equal(model(x), model_ref(x))

        block_hook = model.blocks[0]._diffusers_hook.get_hook("group_offloading")
        staging = _STREAM_PINNED_STAGING.get(block_hook.group.stream)
        assert staging is not None and staging.is_pinned()

    def get_autoencoder_kl_config(self, block_out_channels=None, norm_num_groups=None):
        block_out_channels = block_out_channels or [2, 4]
        norm_num_groups = norm_num_groups or 2
        init_dict = {
            "block_out_channels": block_out_channels,
            "in_channels": 3,
            "out_channels": 3,
            "down_block_types": ["DownEncoderBlock2D"] * len(block_out_channels),
            "up_block_types": ["UpDecoderBlock2D"] * len(block_out_channels),
            "latent_channels": 4,
            "norm_num_groups": norm_num_groups,
            "layers_per_block": 1,
        }
        return init_dict


# Model with conditionally-executed modules, simulating Helios patch_short/patch_mid/patch_long behavior.
# These modules are only called when optional inputs are provided, which means the lazy prefetch
# execution order tracer may not see them on the first forward pass. This can cause a device mismatch
# on subsequent calls when the modules ARE invoked but their weights were never onloaded.
# See: https://github.com/huggingface/diffusers/pull/13211
class DummyModelWithConditionalModules(ModelMixin):
    def __init__(self, in_features: int, hidden_features: int, out_features: int, num_layers: int) -> None:
        super().__init__()

        self.linear_1 = torch.nn.Linear(in_features, hidden_features)
        self.activation = torch.nn.ReLU()
        self.blocks = torch.nn.ModuleList(
            [DummyBlock(hidden_features, hidden_features, hidden_features) for _ in range(num_layers)]
        )
        self.linear_2 = torch.nn.Linear(hidden_features, out_features)

        # These modules are only invoked when optional_input is not None.
        # Output dimension matches hidden_features so they can be added after linear_1.
        self.optional_proj_1 = torch.nn.Linear(in_features, hidden_features)
        self.optional_proj_2 = torch.nn.Linear(in_features, hidden_features)

    def forward(self, x: torch.Tensor, optional_input: torch.Tensor | None = None) -> torch.Tensor:
        x = self.linear_1(x)
        x = self.activation(x)
        if optional_input is not None:
            # Add optional projections after linear_1 so dimensions match (both hidden_features)
            x = x + self.optional_proj_1(optional_input)
            x = x + self.optional_proj_2(optional_input)
        for block in self.blocks:
            x = block(x)
        x = self.linear_2(x)
        return x


class TestConditionalModuleGroupOffload(TestGroupOffload):
    """Tests for conditionally-executed modules under group offloading with streams.

    Regression tests for the case where a module is not executed during the first forward pass
    (when the lazy prefetch execution order is traced), but IS executed on subsequent passes.
    Without the fix, the weights of such modules remain on CPU while the input is on GPU,
    causing a RuntimeError about tensor device mismatch.
    """

    def get_model(self):
        torch.manual_seed(0)
        return DummyModelWithConditionalModules(
            in_features=self.in_features,
            hidden_features=self.hidden_features,
            out_features=self.out_features,
            num_layers=self.num_layers,
        )

    @pytest.mark.parametrize("offload_type", ["leaf_level", "block_level"])
    @pytest.mark.skipif(
        torch.device(torch_device).type not in {"cuda", "xpu", "mps"}
        or not hasattr(torch.get_device_module(torch_device), "Stream"),
        reason="Test requires a CUDA, XPU, or MPS device with stream support.",
    )
    def test_conditional_modules_with_stream(self, offload_type: str):
        """Regression test: conditionally-executed modules must not cause device mismatch when using streams.

        The model contains two optional Linear layers (optional_proj_1, optional_proj_2) that are only
        executed when `optional_input` is provided. This simulates modules like patch_short/patch_mid/
        patch_long in HeliosTransformer3DModel, which are only called when history latents are present.

        When using streams, `LazyPrefetchGroupOffloadingHook` traces the execution order on the first
        forward pass and sets up a prefetch chain so each module pre-loads the next one's weights.
        Modules not executed during this tracing pass are excluded from the prefetch chain.

        The bug: if a module was absent from the first (tracing) pass, its `onload_self` flag gets set
        to False (meaning "someone else will onload me"). But since it's not in the prefetch chain,
        nobody ever does — so its weights remain on CPU. When the module is eventually called in a
        subsequent pass, the input is on GPU but the weights are on CPU, causing a RuntimeError.

        We therefore must invoke the model multiple times:
        1. First pass WITHOUT optional_input: triggers the lazy prefetch tracing. optional_proj_1/2
            are absent, so they are excluded from the prefetch chain.
        2. Second pass WITH optional_input: the regression case. Without the fix, this raises a
            RuntimeError because optional_proj_1/2 weights are still on CPU.
        3. Third pass WITHOUT optional_input: verifies the model remains stable after having seen
            both code paths.
        """

        model = self.get_model()
        model_ref = self.get_model()
        model_ref.load_state_dict(model.state_dict(), strict=True)
        model_ref.to(torch_device)

        model.enable_group_offload(
            torch_device,
            offload_type=offload_type,
            num_blocks_per_group=1,
            use_stream=True,
        )

        x = torch.randn(4, self.in_features).to(torch_device)
        optional_input = torch.randn(4, self.in_features).to(torch_device)

        with torch.no_grad():
            # First forward pass WITHOUT optional_input — this is when the lazy prefetch
            # execution order is traced. optional_proj_1/2 are NOT in the traced order.
            out_ref_no_opt = model_ref(x, optional_input=None)
            out_no_opt = model(x, optional_input=None)
            assert torch.allclose(out_ref_no_opt, out_no_opt, atol=1e-5), (
                f"[{offload_type}] Outputs do not match on first pass (no optional_input)."
            )

            # Second forward pass WITH optional_input — optional_proj_1/2 ARE now called.
            out_ref_with_opt = model_ref(x, optional_input=optional_input)
            out_with_opt = model(x, optional_input=optional_input)
            assert torch.allclose(out_ref_with_opt, out_with_opt, atol=1e-5), (
                f"[{offload_type}] Outputs do not match on second pass (with optional_input)."
            )

            # Third pass again without optional_input — verify stable behavior.
            out_ref_no_opt2 = model_ref(x, optional_input=None)
            out_no_opt2 = model(x, optional_input=None)
            assert torch.allclose(out_ref_no_opt2, out_no_opt2, atol=1e-5), (
                f"[{offload_type}] Outputs do not match on third pass (back to no optional_input)."
            )


# Model whose batch norm running statistics are read directly, without calling the batch norm's forward, like
# pipelines reading `vae.bn.running_mean` / `vae.bn.running_var` of `AutoencoderKLFlux2`.
class DummyModelWithStandaloneBatchNorm(ModelMixin):
    def __init__(self, in_features: int, hidden_features: int, out_features: int, num_layers: int) -> None:
        super().__init__()

        self.linear_1 = torch.nn.Linear(in_features, hidden_features)
        self.blocks = torch.nn.ModuleList(
            [DummyBlock(hidden_features, hidden_features, hidden_features) for _ in range(num_layers)]
        )
        self.linear_2 = torch.nn.Linear(hidden_features, out_features)
        self.bn = torch.nn.BatchNorm1d(out_features, affine=False, track_running_stats=True)
        self.bn.running_mean.copy_(torch.linspace(-1.0, 1.0, out_features))
        self.bn.running_var.copy_(torch.linspace(0.5, 2.0, out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear_1(x)
        for block in self.blocks:
            x = block(x)
        x = self.linear_2(x)
        # Read the running statistics directly instead of calling `self.bn`, like the FLUX.2 pipelines do.
        mean = self.bn.running_mean.to(x.device, x.dtype)
        var = self.bn.running_var.to(x.device, x.dtype)
        return (x - mean) / torch.sqrt(var + self.bn.eps)


@require_torch_accelerator
class TestDirectBufferAccessGroupOffload:
    in_features = 64
    hidden_features = 256
    out_features = 64
    num_layers = 2

    def teardown_method(self):
        gc.collect()
        backend_empty_cache(torch_device)

    def get_model(self):
        torch.manual_seed(0)
        return DummyModelWithStandaloneBatchNorm(
            self.in_features, self.hidden_features, self.out_features, self.num_layers
        )

    @pytest.mark.parametrize("offload_type", ["leaf_level", "block_level"])
    @pytest.mark.parametrize("use_stream", [False, True], ids=["no_stream", "stream"])
    @pytest.mark.parametrize("offload_to_disk", [False, True], ids=["memory", "disk"])
    def test_buffers_read_without_forward_keep_their_values(
        self, offload_type: str, use_stream: bool, offload_to_disk: bool, tmp_path
    ):
        """Buffers read directly, without calling the forward of the module that owns them, must hold their real
        values while offloaded, and the outputs must match the model without offloading.
        """
        if use_stream and torch.device(torch_device).type not in ["cuda", "xpu"]:
            pytest.skip("Test requires a CUDA or XPU device for streams.")

        model_ref = self.get_model().to(torch_device)
        model = self.get_model()
        running_mean = model.bn.running_mean.clone()
        running_var = model.bn.running_var.clone()

        model.enable_group_offload(
            torch_device,
            offload_type=offload_type,
            num_blocks_per_group=1,
            use_stream=use_stream,
            offload_to_disk_path=str(tmp_path) if offload_to_disk else None,
        )

        x = torch.randn(4, self.in_features).to(torch_device)
        with torch.no_grad():
            out_ref = model_ref(x)
            for _ in range(2):
                out = model(x)
                assert torch.equal(model.bn.running_mean.cpu(), running_mean)
                assert torch.equal(model.bn.running_var.cpu(), running_var)
                assert torch.allclose(out_ref, out, atol=1e-5), "Outputs do not match with and without offloading."


@require_torch_accelerator
class TestGroupOffloadingPinCpuMemoryInPlace:
    def test_pin_in_place_skips_staging_and_matches_reference(self, tmp_path):
        model = DummyModel(16, 32, 16, num_layers=3).eval()
        ckpt = tmp_path / "dummy.safetensors"
        safetensors.torch.save_file(model.state_dict(), str(ckpt))
        model.load_state_dict(safetensors.torch.load_file(str(ckpt), device="cpu"), assign=True)
        orig_ptrs = {name: param.data_ptr() for name, param in model.named_parameters()}

        model_ref = DummyModel(16, 32, 16, num_layers=3).eval()
        model_ref.load_state_dict(model.state_dict(), strict=True)
        model_ref.to(torch_device)

        model.enable_group_offload(
            torch_device,
            offload_type="block_level",
            num_blocks_per_group=1,
            use_stream=True,
            record_stream=True,
            low_cpu_mem_usage=True,
            pin_cpu_memory_in_place=True,
        )
        for name, param in model.named_parameters():
            assert param.device.type == "cpu"
            assert param.data_ptr() == orig_ptrs[name]
            assert param.is_pinned(), name

        x = torch.randn(4, 16, device=torch_device)
        with torch.no_grad():
            for _ in range(3):
                assert torch.allclose(model(x), model_ref(x), atol=1e-5)

        block_hook = model.blocks[0]._diffusers_hook.get_hook("group_offloading")
        assert _STREAM_PINNED_STAGING.get(block_hook.group.stream) is None
        for name, param in model.named_parameters():
            assert param.data_ptr() == orig_ptrs[name]

    def test_pin_in_place_requires_streamed_low_cpu_mem_usage(self):
        model = DummyModel(16, 32, 16, num_layers=1)
        with pytest.raises(ValueError, match="pin_cpu_memory_in_place"):
            model.enable_group_offload(
                torch_device, offload_type="block_level", num_blocks_per_group=1, pin_cpu_memory_in_place=True
            )

    def test_pin_in_place_shared_pages_stay_registered_until_last_owner(self, tmp_path):
        # Both models view the same mmap, so their page ranges overlap.
        ckpt = tmp_path / "dummy.safetensors"
        safetensors.torch.save_file(DummyModel(16, 32, 16, num_layers=2).state_dict(), str(ckpt))
        shared = safetensors.torch.load_file(str(ckpt), device="cpu")
        first, second = DummyModel(16, 32, 16, num_layers=2).eval(), DummyModel(16, 32, 16, num_layers=2).eval()
        for model in (first, second):
            model.load_state_dict(shared, assign=True)
        del model, shared
        kwargs = {
            "offload_type": "block_level",
            "num_blocks_per_group": 1,
            "use_stream": True,
            "low_cpu_mem_usage": True,
            "pin_cpu_memory_in_place": True,
        }
        gc.collect()
        before = len(_PINNED_MMAP_REGISTRY)
        first.enable_group_offload(torch_device, **kwargs)
        second.enable_group_offload(torch_device, **kwargs)
        x = torch.randn(4, 16, device=torch_device)
        with torch.no_grad():
            expected = second(x)

        del first
        gc.collect()
        assert all(param.is_pinned() for param in second.parameters())
        with torch.no_grad():
            assert torch.equal(second(x), expected)

        del second
        gc.collect()
        assert len(_PINNED_MMAP_REGISTRY) == before

    def test_pin_in_place_never_partially_covers_a_tensor(self, tmp_path):
        # Odd sizes: the last weight shares a page with "zzz_other", which safetensors stores after it and which
        # extends past that page.
        model = DummyModel(15, 33, 17, num_layers=2).eval()
        ckpt = tmp_path / "dummy.safetensors"
        safetensors.torch.save_file({**model.state_dict(), "zzz_other": torch.randn(64, 32)}, str(ckpt))
        loaded = safetensors.torch.load_file(str(ckpt), device="cpu")
        other = loaded.pop("zzz_other")
        model.load_state_dict(loaded, assign=True)
        model.enable_group_offload(
            torch_device,
            offload_type="block_level",
            num_blocks_per_group=1,
            use_stream=True,
            low_cpu_mem_usage=True,
            pin_cpu_memory_in_place=True,
        )
        assert all(param.is_pinned() for param in model.parameters())

        registered_ranges = _PINNED_MMAP_REGISTRY.ranges()
        for tensor in [other, *loaded.values()]:
            begin = tensor.untyped_storage().data_ptr()
            end = begin + tensor.untyped_storage().nbytes()
            overlapping = [(s, e) for s, e in registered_ranges if s < end and begin < e]
            assert len(overlapping) == 1 and overlapping[0][0] <= begin and end <= overlapping[0][1]
        assert torch.equal(other.to(torch_device).cpu(), other)

    def test_pin_in_place_leaves_tensors_not_in_a_file_to_staging(self):
        model = DummyModel(16, 32, 16, num_layers=2).eval()
        model_ref = DummyModel(16, 32, 16, num_layers=2).eval()
        model_ref.load_state_dict(model.state_dict())
        model_ref.to(torch_device)
        gc.collect()
        before = len(_PINNED_MMAP_REGISTRY)
        model.enable_group_offload(
            torch_device,
            offload_type="block_level",
            num_blocks_per_group=1,
            use_stream=True,
            low_cpu_mem_usage=True,
            pin_cpu_memory_in_place=True,
        )
        assert len(_PINNED_MMAP_REGISTRY) == before
        assert not any(param.is_pinned() for param in model.parameters())
        x = torch.randn(4, 16, device=torch_device)
        with torch.no_grad():
            assert torch.equal(model(x), model_ref(x))

    def test_pin_in_place_non_linux_falls_back_to_staging(self, tmp_path, monkeypatch, caplog):
        model = DummyModel(16, 32, 16, num_layers=2).eval()
        ckpt = tmp_path / "dummy.safetensors"
        safetensors.torch.save_file(model.state_dict(), str(ckpt))
        model.load_state_dict(safetensors.torch.load_file(str(ckpt), device="cpu"), assign=True)

        model_ref = DummyModel(16, 32, 16, num_layers=2).eval()
        model_ref.load_state_dict(model.state_dict(), strict=True)
        model_ref.to(torch_device)

        monkeypatch.setattr(group_offloading.sys, "platform", "darwin")
        logger = diffusers_logging.get_logger("diffusers.hooks.group_offloading")
        with caplog.at_level(logging.WARNING, logger=logger.name):
            model.enable_group_offload(
                torch_device,
                offload_type="block_level",
                num_blocks_per_group=1,
                use_stream=True,
                low_cpu_mem_usage=True,
                pin_cpu_memory_in_place=True,
            )
        assert "only supported on Linux" in caplog.text
        assert not any(param.is_pinned() for param in model.parameters())
        x = torch.randn(4, 16, device=torch_device)
        with torch.no_grad():
            assert torch.allclose(model(x), model_ref(x), atol=1e-5)


def test_clear_last_cuda_error_only_touches_loaded_runtimes(monkeypatch):
    loaded = {"libcudart.so.12", "libamdhip64.so.7"}
    modes, cleared = [], []

    class FakeLibrary:
        def __init__(self, library, mode=0):
            modes.append(mode)
            if library not in loaded:
                raise OSError(f"{library} is not loaded")
            self.library = library

        def __getattr__(self, name):
            return lambda: cleared.append((self.library, name))

    monkeypatch.setattr(group_offloading.ctypes, "CDLL", FakeLibrary)
    group_offloading._clear_last_cuda_error()

    assert modes and all(mode & group_offloading.os.RTLD_NOLOAD for mode in modes)
    assert cleared == [("libcudart.so.12", "cudaGetLastError"), ("libamdhip64.so.7", "hipGetLastError")]


def test_pinned_mmap_registry_release_skips_when_cuda_unavailable(monkeypatch):
    registry = _PinnedMmapRegistry()
    storage = torch.zeros(4, dtype=torch.float32).untyped_storage()
    mapping = (0x1000, 0x2000)
    registry._entries[mapping] = _PinnedMmapEntry(refcount=1, storage=storage)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch.cuda, "cudart", lambda: (_ for _ in ()).throw(AssertionError("cudart should not be called"))
    )
    registry.release([mapping])
    assert len(registry) == 0
