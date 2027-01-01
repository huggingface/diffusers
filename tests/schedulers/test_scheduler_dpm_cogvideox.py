import unittest

import torch

from diffusers import CogVideoXDPMScheduler


class CogVideoXDPMSchedulerZeroSNRTest(unittest.TestCase):
    # CogVideoXDPMScheduler has no SchedulerCommonTest suite yet (see #15727); this covers the
    # same class of bug as test_scheduler_ddim_cogvideox.py's zero-SNR regression, found while
    # fixing the PR #15756 review comment: with `rescale_betas_zero_snr=True` the terminal
    # timestep has `alpha_prod_t == 0`, which divides by zero in the epsilon branch and takes
    # `log(0)` in `get_variables`, producing inf/NaN regardless of `sample`'s dtype.
    def test_zero_snr_stays_finite(self):
        scheduler = CogVideoXDPMScheduler(rescale_betas_zero_snr=True, timestep_spacing="trailing")
        scheduler.set_timesteps(4)

        generator = torch.manual_seed(0)
        sample = torch.randn(1, 4, 8, 8, generator=generator, dtype=torch.float16)
        model_output = torch.randn(1, 4, 8, 8, generator=generator, dtype=torch.float16)

        old_pred_original_sample = None
        prev_timestep = None
        for t in scheduler.timesteps:
            sample, old_pred_original_sample = scheduler.step(
                model_output, old_pred_original_sample, t.item(), prev_timestep, sample, generator=generator
            )
            prev_timestep = t.item()

        assert torch.isfinite(sample).all()
