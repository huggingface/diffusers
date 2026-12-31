import unittest

import torch

from diffusers import CogVideoXDDIMScheduler


class CogVideoXDDIMSchedulerZeroSNRTest(unittest.TestCase):
    # CogVideoXDDIMScheduler has no SchedulerCommonTest suite yet (see #15727); this covers
    # just the regression reported on PR #15756: with the default "scaled_linear" beta
    # schedule, `alphas_cumprod` stays float64 regardless of the sample's dtype, so an
    # epsilon clamp based on `alpha_prod_t`'s own dtype can still underflow to zero once the
    # division resolves to a lower-precision sample dtype (e.g. float16).
    def test_zero_snr_fp16_stays_finite(self):
        scheduler = CogVideoXDDIMScheduler(rescale_betas_zero_snr=True, clip_sample=False, timestep_spacing="trailing")
        scheduler.set_timesteps(4)

        generator = torch.manual_seed(0)
        sample = torch.randn(1, 4, 8, 8, generator=generator, dtype=torch.float16)
        model_output = torch.randn(1, 4, 8, 8, generator=generator, dtype=torch.float16)

        for t in scheduler.timesteps:
            sample = scheduler.step(model_output, t, sample).prev_sample

        assert torch.isfinite(sample).all()
