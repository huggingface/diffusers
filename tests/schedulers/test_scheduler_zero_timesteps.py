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

import unittest

from diffusers import (
    CMStochasticIterativeScheduler,
    CogVideoXDDIMScheduler,
    CogVideoXDPMScheduler,
    DDIMInverseScheduler,
    DDIMParallelScheduler,
    DDIMScheduler,
    DDPMParallelScheduler,
    DDPMScheduler,
    DPMSolverSinglestepScheduler,
    HeunDiscreteScheduler,
    LCMScheduler,
    PNDMScheduler,
    RePaintScheduler,
    TCDScheduler,
    UnCLIPScheduler,
)


SCHEDULER_CLASSES = [
    CMStochasticIterativeScheduler,
    CogVideoXDDIMScheduler,
    CogVideoXDPMScheduler,
    DDIMInverseScheduler,
    DDIMParallelScheduler,
    DDIMScheduler,
    DDPMParallelScheduler,
    DDPMScheduler,
    DPMSolverSinglestepScheduler,
    HeunDiscreteScheduler,
    LCMScheduler,
    PNDMScheduler,
    RePaintScheduler,
    TCDScheduler,
    UnCLIPScheduler,
]

# Schedulers whose `set_timesteps` accepts a custom `timesteps` argument instead of `num_inference_steps`.
CUSTOM_TIMESTEPS_SCHEDULER_CLASSES = [
    CMStochasticIterativeScheduler,
    DDPMParallelScheduler,
    DDPMScheduler,
    DPMSolverSinglestepScheduler,
    HeunDiscreteScheduler,
    LCMScheduler,
    TCDScheduler,
]


class ZeroTimestepsSchedulerTest(unittest.TestCase):
    def test_non_positive_num_inference_steps_raises(self):
        for scheduler_class in SCHEDULER_CLASSES:
            for num_inference_steps in (0, -1):
                with self.subTest(scheduler=scheduler_class.__name__, num_inference_steps=num_inference_steps):
                    scheduler = scheduler_class()
                    with self.assertRaisesRegex(
                        ValueError, f"`num_inference_steps` must be > 0, got {num_inference_steps}."
                    ):
                        scheduler.set_timesteps(num_inference_steps)

    def test_positive_num_inference_steps_still_works(self):
        for scheduler_class in SCHEDULER_CLASSES:
            with self.subTest(scheduler=scheduler_class.__name__):
                scheduler = scheduler_class()
                scheduler.set_timesteps(10)
                self.assertGreater(len(scheduler.timesteps), 0)

    def test_custom_timesteps_still_work(self):
        for scheduler_class in CUSTOM_TIMESTEPS_SCHEDULER_CLASSES:
            with self.subTest(scheduler=scheduler_class.__name__):
                scheduler = scheduler_class()
                scheduler.set_timesteps(timesteps=[30, 20, 10, 0])
                self.assertGreater(len(scheduler.timesteps), 0)
