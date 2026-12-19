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

import torch
import torch.nn as nn

from diffusers.guiders import (
    AutoGuidance,
    PerturbedAttentionGuidance,
    SkipLayerGuidance,
    SmoothedEnergyGuidance,
)
from diffusers.hooks import HookRegistry
from diffusers.hooks._helpers import TransformerBlockMetadata, TransformerBlockRegistry
from diffusers.models.attention_processor import Attention


class _DummyBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn1 = Attention(query_dim=4, heads=1, dim_head=4)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.attn1(hidden_states)


TransformerBlockRegistry.register(
    _DummyBlock,
    TransformerBlockMetadata(return_hidden_states_index=None, return_encoder_hidden_states_index=None),
)


class _DummyDenoiser(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.transformer_blocks = nn.ModuleList([_DummyBlock(), _DummyBlock()])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.transformer_blocks:
            x = block(x)
        return x


def test_smoothed_energy_guidance_prepare_models_increments_and_attaches_hook():
    denoiser = _DummyDenoiser()
    guider = SmoothedEnergyGuidance(guidance_scale=5.0, seg_guidance_layers=0, seg_guidance_stop=1.0)
    guider.set_state(step=1, num_inference_steps=4, timestep=torch.tensor(100))

    assert guider.seg_guidance_config[0].indices == [0]

    guider.prepare_models(denoiser)
    assert guider._count_prepared == 1
    assert guider.is_conditional is True

    # Pass 2 is unconditional (CFG), pass 3 is SEG conditional (_count_prepared == 3).
    guider.prepare_models(denoiser)
    assert guider._count_prepared == 2
    assert guider.is_conditional is False

    guider.prepare_models(denoiser)
    assert guider._count_prepared == 3
    assert guider.is_conditional is True
    registry = HookRegistry.check_if_exists_or_initialize(denoiser.transformer_blocks[0].attn1.to_q)
    assert "SmoothedEnergyGuidance_0" in registry.hooks

    guider.cleanup_models(denoiser)
    assert "SmoothedEnergyGuidance_0" not in registry.hooks


def test_layer_guidance_normalizes_int_layer_indices_to_lists():
    denoiser = _DummyDenoiser()

    slg = SkipLayerGuidance(guidance_scale=5.0, skip_layer_guidance_layers=0, skip_layer_guidance_stop=1.0)
    assert slg.skip_layer_config[0].indices == [0]
    slg.set_state(step=0, num_inference_steps=2, timestep=torch.tensor(100))
    slg.prepare_models(denoiser)
    slg.prepare_models(denoiser)
    slg.cleanup_models(denoiser)

    ag = AutoGuidance(guidance_scale=5.0, auto_guidance_layers=0, dropout=0.5)
    assert ag.auto_guidance_config[0].indices == [0]
    ag.set_state(step=0, num_inference_steps=2, timestep=torch.tensor(100))
    ag.prepare_models(denoiser)
    ag.prepare_models(denoiser)
    ag.cleanup_models(denoiser)

    pag = PerturbedAttentionGuidance(guidance_scale=5.0, perturbed_guidance_layers=0)
    assert pag.skip_layer_config[0].indices == [0]
    pag.set_state(step=0, num_inference_steps=2, timestep=torch.tensor(100))
    pag.prepare_models(denoiser)
    pag.prepare_models(denoiser)
    pag.cleanup_models(denoiser)
