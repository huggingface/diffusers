import unittest

from diffusers import (
    CMStochasticIterativeScheduler,
    CogVideoXDDIMScheduler,
    CogVideoXDPMScheduler,
    DDIMInverseScheduler,
    DDIMParallelScheduler,
    DDPMParallelScheduler,
    DDPMScheduler,
    DDIMScheduler,
    HeunDiscreteScheduler,
    LCMScheduler,
    PNDMScheduler,
    RePaintScheduler,
    TCDScheduler,
    UnCLIPScheduler,
    DPMSolverSinglestepScheduler,
)


class ZeroTimestepsSchedulerTest(unittest.TestCase):
    def test_zero_num_inference_steps_raises(self):
        schedulers = [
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
        for scheduler_class in schedulers:
            with self.subTest(scheduler=scheduler_class.__name__):
                scheduler = scheduler_class()
                with self.assertRaisesRegex(ValueError, "`num_inference_steps` must be > 0, got 0."):
                    scheduler.set_timesteps(0)
