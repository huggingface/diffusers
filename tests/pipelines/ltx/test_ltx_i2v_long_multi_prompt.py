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

import pytest
import torch

from diffusers import FlowMatchEulerDiscreteScheduler, LTXEulerAncestralRFScheduler, LTXI2VLongMultiPromptPipeline


@pytest.mark.parametrize("scheduler_cls", [FlowMatchEulerDiscreteScheduler, LTXEulerAncestralRFScheduler])
@pytest.mark.parametrize(
    "sigmas", [None, [1.0, 0.5, 0.0], torch.tensor([1.0, 0.5, 0.0])], ids=["auto", "list", "tensor"]
)
def test_denoising_schedule_reaches_zero(scheduler_cls, sigmas):
    scheduler = scheduler_cls()
    pipe = LTXI2VLongMultiPromptPipeline(
        scheduler=scheduler, vae=None, text_encoder=None, tokenizer=None, transformer=None
    )
    device = torch.device("cpu")
    num_inference_steps = 2 if sigmas is None else 3

    timesteps = pipe._prepare_timesteps(num_inference_steps, sigmas, device)

    sample = torch.ones(1, device=device)
    generator = torch.Generator(device=device).manual_seed(0)
    for timestep in timesteps:
        sample = scheduler.step(torch.ones_like(sample), timestep, sample, generator=generator, return_dict=False)[0]

    assert scheduler.sigmas[scheduler.step_index].item() == 0.0
    assert len(timesteps) == pipe.num_timesteps == 2


def test_flow_match_explicit_sigmas_without_terminal_zero():
    scheduler = FlowMatchEulerDiscreteScheduler()
    pipe = LTXI2VLongMultiPromptPipeline(
        scheduler=scheduler, vae=None, text_encoder=None, tokenizer=None, transformer=None
    )

    timesteps = pipe._prepare_timesteps(3, [1.0, 0.5], torch.device("cpu"))

    torch.testing.assert_close(timesteps, scheduler.timesteps)


def test_flow_match_shift_terminal_keeps_final_step():
    scheduler = FlowMatchEulerDiscreteScheduler(shift_terminal=0.1)
    pipe = LTXI2VLongMultiPromptPipeline(
        scheduler=scheduler, vae=None, text_encoder=None, tokenizer=None, transformer=None
    )
    device = torch.device("cpu")

    timesteps = pipe._prepare_timesteps(3, [1.0, 0.5, 0.0], device)

    sample = torch.ones(1, device=device)
    for timestep in timesteps:
        sample = scheduler.step(torch.ones_like(sample), timestep, sample, return_dict=False)[0]

    # shift_terminal moves the supplied 0.0 to 0.1, so the 0.1 -> 0.0 step must still run.
    assert len(timesteps) == pipe.num_timesteps == 3
    assert scheduler.sigmas[scheduler.step_index].item() == 0.0
