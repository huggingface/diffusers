# Copyright 2026 Stability AI, Katherine Crowson and The HuggingFace Team. All rights reserved.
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

import unittest

import torch

from diffusers import FlowMatchEulerDiscreteScheduler, FlowMatchHeunDiscreteScheduler
from diffusers.schedulers.scheduling_flow_match_heun_discrete import FlowMatchHeunDiscreteSchedulerOutput

from ..testing_utils import require_accelerator, torch_device


class FlowMatchHeunDiscreteSchedulerTest(unittest.TestCase):
    scheduler_class = FlowMatchHeunDiscreteScheduler

    @require_accelerator
    def test_scale_noise_accelerator_cpu_sigmas_noncontiguous_video(self):
        shape = (2, 4, 3, 4, 5)
        sample = torch.linspace(-1.0, 1.0, 480, device=torch_device).reshape(shape).transpose(-1, -2)
        noise = torch.linspace(0.75, -0.5, 480, device=torch_device).reshape(shape).transpose(-1, -2)
        self.assertFalse(sample.is_contiguous())
        self.assertFalse(noise.is_contiguous())

        for after_step in (False, True):
            with self.subTest(after_step=after_step):
                schedulers = [self.scheduler_class(shift=3.0) for _ in range(3)]
                for scheduler, latents in zip(schedulers, (sample, sample[:1], sample[1:])):
                    scheduler.set_timesteps(8)
                    if after_step:
                        scheduler.set_begin_index(2)
                        scheduler.step(torch.zeros_like(latents), scheduler.timesteps[2], latents)
                    self.assertEqual(scheduler.sigmas.device.type, "cpu")
                    self.assertEqual(scheduler.step_index, 3 if after_step else None)

                scheduler, *references = schedulers
                timesteps = scheduler.timesteps[[0, 6]]
                actual = scheduler.scale_noise(sample, timesteps, noise)
                expected = torch.cat(
                    [
                        reference.scale_noise(sample[i : i + 1], timesteps[i : i + 1], noise[i : i + 1])
                        for i, reference in enumerate(references)
                    ]
                )
                torch.testing.assert_close(actual, expected)
                self.assertEqual(actual.device, sample.device)
                self.assertEqual(actual.dtype, sample.dtype)
                for scheduler in schedulers:
                    self.assertEqual(scheduler.step_index, 3 if after_step else None)
                    self.assertEqual(scheduler.sigmas.device.type, "cpu")

    def test_scale_noise_batched_timesteps(self):
        scheduler = self.scheduler_class()
        scheduler.set_timesteps(10)

        sample = torch.zeros(2, 4, 4, 4, dtype=torch.float32)
        noise = torch.ones(2, 4, 4, 4, dtype=torch.float32)

        # Distinct per-sample timesteps (e.g. training or differential diffusion)
        batched_t = torch.stack([scheduler.timesteps[0], scheduler.timesteps[4]])
        scaled = scheduler.scale_noise(sample, batched_t, noise)
        self.assertEqual(scaled.shape, sample.shape)
        self.assertIsNone(scheduler.step_index)
        torch.testing.assert_close(scaled[0], torch.full_like(sample[0], scheduler.sigmas[0].item()))
        torch.testing.assert_close(scaled[1], torch.full_like(sample[1], scheduler.sigmas[4].item()))

        # Repeated batched timesteps as passed by img2img/inpaint pipelines (including 3-D packed latents)
        packed_sample = torch.zeros(3, 16, 8, dtype=torch.float32)
        packed_noise = torch.ones_like(packed_sample)
        repeated_t = scheduler.timesteps[2:3].repeat(3)
        scaled_packed = scheduler.scale_noise(packed_sample, repeated_t, packed_noise)
        self.assertEqual(scaled_packed.shape, packed_sample.shape)
        self.assertIsNone(scheduler.step_index)
        torch.testing.assert_close(scaled_packed, torch.full_like(packed_sample, scheduler.sigmas[2].item()))

    def test_scale_noise_does_not_mutate_step_index_across_repeated_calls(self):
        scheduler = self.scheduler_class()
        scheduler.set_timesteps(10)

        sample = torch.zeros(1, 4, 4, 4, dtype=torch.float32)
        noise = torch.ones_like(sample)

        out_a = scheduler.scale_noise(sample, scheduler.timesteps[0:1], noise)
        self.assertIsNone(scheduler.step_index)
        torch.testing.assert_close(out_a, torch.full_like(sample, scheduler.sigmas[0].item()))

        out_b = scheduler.scale_noise(sample, scheduler.timesteps[6:7], noise)
        self.assertIsNone(scheduler.step_index)
        torch.testing.assert_close(out_b, torch.full_like(sample, scheduler.sigmas[6].item()))

    def test_scale_noise_before_set_begin_index_and_step_loop(self):
        ref_scheduler = self.scheduler_class()
        ref_scheduler.set_timesteps(5)
        ref_scheduler.set_begin_index(0)

        scheduler = self.scheduler_class()
        scheduler.set_timesteps(5)
        # Prior scale_noise call must not lock _step_index or interfere with set_begin_index/step
        _ = scheduler.scale_noise(
            torch.zeros(1, 4, 4, 4),
            scheduler.timesteps[4:5],
            torch.ones(1, 4, 4, 4),
        )
        self.assertIsNone(scheduler.step_index)
        scheduler.set_begin_index(0)

        x = torch.linspace(-1.0, 1.0, 64).reshape(1, 4, 4, 4)
        ref_x = x.clone()
        for t in scheduler.timesteps:
            model_out = 0.25 * x
            ref_model_out = 0.25 * ref_x
            x = scheduler.step(model_out, t, x).prev_sample
            ref_x = ref_scheduler.step(ref_model_out, t, ref_x).prev_sample

        self.assertEqual(scheduler.step_index, len(scheduler.timesteps))
        torch.testing.assert_close(x, ref_x)

    def test_scale_noise_scalar_and_0d_timestep(self):
        scheduler = self.scheduler_class()
        scheduler.set_timesteps(8)

        sample = torch.zeros(2, 4, 4, 4, dtype=torch.float32)
        noise = torch.ones_like(sample)
        expected = torch.full_like(sample, scheduler.sigmas[3].item())

        out_float = scheduler.scale_noise(sample, scheduler.timesteps[3].item(), noise)
        out_0d = scheduler.scale_noise(sample, scheduler.timesteps[3], noise)
        out_1d_single = scheduler.scale_noise(sample, scheduler.timesteps[3:4], noise)

        self.assertIsNone(scheduler.step_index)
        torch.testing.assert_close(out_float, expected)
        torch.testing.assert_close(out_0d, expected)
        torch.testing.assert_close(out_1d_single, expected)

    def test_scale_noise_preserves_dtype_and_device(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            scheduler = self.scheduler_class()
            scheduler.set_timesteps(6)

            sample = torch.zeros(2, 4, 4, 4, dtype=dtype)
            noise = torch.ones_like(sample)
            batched_t = torch.stack([scheduler.timesteps[0], scheduler.timesteps[4]])

            out = scheduler.scale_noise(sample, batched_t, noise)
            self.assertEqual(out.dtype, dtype)
            self.assertEqual(out.device, sample.device)
            expected_0 = torch.full_like(sample[0], scheduler.sigmas[0].to(dtype).item())
            expected_1 = torch.full_like(sample[1], scheduler.sigmas[4].to(dtype).item())
            torch.testing.assert_close(out[0], expected_0)
            torch.testing.assert_close(out[1], expected_1)

        # Verify sigmas are moved to sample.device even when set_timesteps used default CPU device
        scheduler = self.scheduler_class()
        scheduler.set_timesteps(5)
        scheduler.set_begin_index(0)
        meta_sample = torch.empty(2, 4, 4, 4, device="meta", dtype=torch.float16)
        meta_noise = torch.empty_like(meta_sample)
        meta_out = scheduler.scale_noise(meta_sample, scheduler.timesteps[0:1].repeat(2), meta_noise)
        self.assertEqual(meta_out.device.type, "meta")
        self.assertEqual(meta_out.dtype, torch.float16)
        self.assertEqual(meta_out.shape, meta_sample.shape)

    def test_scale_noise_respects_begin_index_and_step_index_inpainting(self):
        scheduler = self.scheduler_class()
        scheduler.set_timesteps(5)

        t_start = 1
        begin_index = t_start * scheduler.order
        timesteps = scheduler.timesteps[begin_index:]
        scheduler.set_begin_index(begin_index)

        clean = torch.zeros(2, 4, 4, 4, dtype=torch.float32)
        noise = torch.ones_like(clean)

        # Initial img2img/inpaint noising before first step uses begin_index without mutating step_index
        latents = scheduler.scale_noise(clean, timesteps[:1].repeat(2), noise)
        self.assertIsNone(scheduler.step_index)
        torch.testing.assert_close(latents, torch.full_like(clean, scheduler.sigmas[begin_index].item()))

        # During denoising loop, post-step scale_noise uses updated step_index matching timesteps[i + 1]
        for i, t in enumerate(timesteps):
            latents = scheduler.step(torch.zeros_like(latents), t, latents).prev_sample
            if i < len(timesteps) - 1:
                next_t = torch.tensor([timesteps[i + 1]])
                re_noised = scheduler.scale_noise(clean, next_t, noise)
                expected_sigma = scheduler.sigmas[begin_index + i + 1].item()
                torch.testing.assert_close(re_noised, torch.full_like(clean, expected_sigma))

    def test_scale_noise_matches_flow_match_euler_without_set_timesteps(self):
        for shift in (1.0, 3.0):
            euler = FlowMatchEulerDiscreteScheduler(shift=shift)
            heun = self.scheduler_class(shift=shift)

            sample = torch.linspace(-1.0, 1.0, 128).reshape(2, 4, 4, 4)
            noise = torch.linspace(1.0, -1.0, 128).reshape(2, 4, 4, 4)
            batched_t = torch.stack([heun.timesteps[100], heun.timesteps[500]])

            euler_out = euler.scale_noise(sample, batched_t, noise)
            heun_out = heun.scale_noise(sample, batched_t, noise)
            torch.testing.assert_close(heun_out, euler_out)
            self.assertIsNone(heun.step_index)

    def test_full_loop_and_invalid_integer_timestep(self):
        scheduler = self.scheduler_class()
        scheduler.set_timesteps(4)

        sample = torch.ones(1, 4, 4, 4, dtype=torch.float32)
        with self.assertRaises(ValueError):
            scheduler.step(torch.zeros_like(sample), 0, sample)

        output = scheduler.step(torch.zeros_like(sample), scheduler.timesteps[0], sample)
        self.assertIsInstance(output, FlowMatchHeunDiscreteSchedulerOutput)
        self.assertFalse(scheduler.state_in_first_order)

        (prev_tuple,) = scheduler.step(
            torch.zeros_like(sample), scheduler.timesteps[1], output.prev_sample, return_dict=False
        )
        self.assertEqual(prev_tuple.shape, sample.shape)
        self.assertTrue(scheduler.state_in_first_order)
