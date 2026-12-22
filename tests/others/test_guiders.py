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

import torch

from diffusers.guiders.adaptive_projected_guidance_mix import normalized_guidance
from diffusers.guiders.frequency_decoupled_guidance import project

from ..testing_utils import torch_device


def test_adaptive_projected_mix_guidance_runs_on_fp64_unsupported_devices():
    pred_cond = torch.randn(1, 4, 8, 8, device=torch_device)
    pred_uncond = torch.randn(1, 4, 8, 8, device=torch_device)

    guided = normalized_guidance(pred_cond, pred_uncond, guidance_scale=4.0)

    assert guided.device.type == torch.device(torch_device).type
    assert guided.dtype == pred_cond.dtype
    assert guided.shape == pred_cond.shape
    assert torch.isfinite(guided).all()


def test_frequency_decoupled_guidance_project_runs_on_fp64_unsupported_devices():
    v0 = torch.randn(1, 4, 8, 8, device=torch_device)
    v1 = torch.randn(1, 4, 8, 8, device=torch_device)

    parallel, orthogonal = project(v0, v1, upcast_to_double=True)

    for tensor in (parallel, orthogonal):
        assert tensor.device.type == torch.device(torch_device).type
        assert tensor.dtype == v0.dtype
        assert tensor.shape == v0.shape
        assert torch.isfinite(tensor).all()
