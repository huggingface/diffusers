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
import os

import pytest
import torch
from torch import nn

from diffusers import ConfigMixin, ModelMixin
from diffusers.configuration_utils import register_to_config
from diffusers.pipelines.cosmos.mixed_precision import FIRST_LAST_N_FP8_POLICY, Cosmos3MixedPrecisionConfig


class _TinyModelOptFP8Transformer(ModelMixin, ConfigMixin):
    config_name = "config.json"

    @register_to_config
    def __init__(self, dim: int = 4):
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, hidden_states):
        return self.proj(hidden_states)


@pytest.fixture
def transformer_with_checkpoint_policy(tmp_path):
    """A model whose on-disk config declares the ModelOpt FP8 step policy, like a `from_pretrained` checkpoint."""
    model = _TinyModelOptFP8Transformer()
    model.save_config(tmp_path)
    config_path = os.path.join(tmp_path, "config.json")
    with open(config_path) as f:
        config = json.load(f)
    # `ModelMixin.from_pretrained` strips `quantization_config` from the in-memory config, so the on-disk
    # `config.json` (found through `_name_or_path`) is the only source of `runtime.diffusion_step_policy`.
    config["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "FP8",
        "runtime": {"diffusion_step_policy": FIRST_LAST_N_FP8_POLICY},
    }
    with open(config_path, "w") as f:
        json.dump(config, f)
    model.register_to_config(_name_or_path=str(tmp_path))
    return model


def test_resolve_reads_checkpoint_policy(transformer_with_checkpoint_policy):
    policy = Cosmos3MixedPrecisionConfig.resolve(transformer_with_checkpoint_policy)

    assert policy.format == "fp8"
    assert (policy.first_steps, policy.last_steps) == (3, 3)


def test_resolve_reads_checkpoint_policy_through_torch_compile(transformer_with_checkpoint_policy):
    # `pipe.transformer = torch.compile(pipe.transformer)` replaces the model with an `OptimizedModule`, which has no
    # `load_config`. The checkpoint policy must still resolve, not silently fall back to all-W8A8.
    compiled = torch.compile(transformer_with_checkpoint_policy, backend="eager")
    assert type(compiled) is not type(transformer_with_checkpoint_policy)

    assert Cosmos3MixedPrecisionConfig.resolve(compiled) == Cosmos3MixedPrecisionConfig.resolve(
        transformer_with_checkpoint_policy
    )


def test_resolve_reads_checkpoint_policy_through_forwarding_wrapper(transformer_with_checkpoint_policy):
    # Any wrapper that forwards attribute access must resolve the same policy as the bare model.
    class ForwardingWrapper:
        def __init__(self, module):
            self._module = module

        def __getattr__(self, name):
            return getattr(self._module, name)

        def named_modules(self):
            return self._module.named_modules()

    wrapped = ForwardingWrapper(transformer_with_checkpoint_policy)

    assert Cosmos3MixedPrecisionConfig.resolve(wrapped) == Cosmos3MixedPrecisionConfig.resolve(
        transformer_with_checkpoint_policy
    )
