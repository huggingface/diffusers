import unittest

import torch

from diffusers import DiscreteDDIMScheduler


class DiscreteDDIMSchedulerTest(unittest.TestCase):
    def get_scheduler(self, **kwargs):
        config = {"num_inference_steps": 8}
        config.update(kwargs)
        return DiscreteDDIMScheduler(**config)

    def test_set_timesteps(self):
        scheduler = self.get_scheduler()
        scheduler.set_timesteps(16)
        self.assertEqual(scheduler.num_inference_steps, 16)
        self.assertEqual(len(scheduler.timesteps), 16)
        torch.testing.assert_close(scheduler.timesteps, 1 - torch.arange(16) / 16)

    def test_set_timesteps_invalid(self):
        scheduler = self.get_scheduler()
        with self.assertRaises(ValueError):
            scheduler.set_timesteps(0)

    def test_last_step_commits_predicted_tokens(self):
        # On the final step alpha_s = 1, so the posterior deterministically commits the sampled clean tokens.
        n = 8
        scheduler = self.get_scheduler(num_inference_steps=n)
        scheduler.set_timesteps(n)
        sample = torch.randint(0, 100, (2, 16))
        logits = torch.zeros(2, 16, 100)
        out = scheduler.step(logits, step_index=n - 1, sample=sample)
        self.assertTrue(torch.equal(out.prev_sample, out.pred_original_sample))
        # alpha_s = 1 leaves the clean route as the only one with mass, so every position commits.
        self.assertTrue(bool(out.committed_mask.all()))

    def test_binary_posterior_for_agreeing_and_disagreeing_tokens(self):
        scheduler = self.get_scheduler(num_inference_steps=4)
        sample = torch.arange(2).view(2, 1).expand(2, 8192)
        logits = torch.tensor([1.0, 0.0]).expand(*sample.shape, 2)
        out = scheduler.step(logits, 1, sample, generator=torch.Generator().manual_seed(0))

        prior = torch.tensor([0.75, 0.25])
        transition = torch.tensor([[0.75, 0.25], [0.25, 0.75]])
        joint = transition * prior
        posterior = joint[:, 0] / joint.sum(dim=1)
        observed = (out.prev_sample == 0).float().mean(dim=1)
        torch.testing.assert_close(observed, posterior, atol=0.02, rtol=0)

    def test_step_output_shapes(self):
        scheduler = self.get_scheduler()
        scheduler.set_timesteps(8)
        sample = torch.randint(0, 100, (3, 16))
        logits = torch.randn(3, 16, 100)
        out = scheduler.step(logits, step_index=2, sample=sample)
        self.assertEqual(out.prev_sample.shape, sample.shape)
        self.assertEqual(out.pred_original_sample.shape, sample.shape)
        self.assertEqual(out.sampled_probs.shape, sample.shape)
        self.assertEqual(out.committed_mask.shape, sample.shape)
        self.assertIsNone(out.edited_mask)

    def test_return_tuple(self):
        scheduler = self.get_scheduler()
        scheduler.set_timesteps(8)
        sample = torch.randint(0, 100, (1, 16))
        logits = torch.randn(1, 16, 100)
        out = scheduler.step(logits, step_index=2, sample=sample, return_dict=False)
        self.assertIsInstance(out, tuple)
        # Fixed arity, always including the trailing `edited_mask` even when it is None (matches AmusedScheduler).
        self.assertEqual(len(out), 6)
        self.assertIsNone(out[-1])

    def test_to_loo_only_shifts_observed_token(self):
        # The denoiser->LOO conversion moves only the observed token's logit at each position (eq. 13).
        scheduler = self.get_scheduler()
        sample = torch.randint(0, 100, (2, 16))
        logits = torch.randn(2, 16, 100)
        loo = scheduler._to_loo_logits(logits, sample, alpha=0.4)
        diff = loo - logits
        moved = diff.abs() > 0
        self.assertTrue(torch.equal(moved.sum(dim=-1), torch.ones(2, 16, dtype=torch.long)))

    def test_set_timesteps_with_corrector(self):
        scheduler = self.get_scheduler(corrector_steps=2)
        scheduler.set_timesteps(7)
        self.assertEqual(len(scheduler.timesteps), 7)
        self.assertEqual(scheduler.is_corrector, [False, True, True, False, True, True, False])
        expected_alphas = [0.0, 1 / 3, 1 / 3, 1 / 3, 2 / 3, 2 / 3, 2 / 3, 1.0]
        torch.testing.assert_close(torch.tensor(scheduler.alphas), torch.tensor(expected_alphas))

    def test_step_correct_output_shapes(self):
        scheduler = self.get_scheduler(corrector_steps=1, corrector_k=4)
        scheduler.set_timesteps(8)
        sample = torch.randint(0, 100, (3, 16))
        logits = torch.randn(3, 16, 100)
        out = scheduler._step_correct(logits, step_index=2, sample=sample)
        self.assertEqual(out.prev_sample.shape, sample.shape)
        self.assertEqual(out.prev_sample.dtype, sample.dtype)
        # A sweep reports at full sequence length, not `(batch, corrector_k)`.
        self.assertEqual(out.pred_original_sample.shape, sample.shape)
        self.assertEqual(out.sampled_probs.shape, sample.shape)
        self.assertEqual(out.committed_mask.shape, sample.shape)
        self.assertIsNone(out.pred_logits)

    def test_step_correct_resamples_at_most_k(self):
        # A corrector sweep holds all but `corrector_k` positions per row fixed.
        k = 3
        scheduler = self.get_scheduler(corrector_steps=1, corrector_k=k)
        scheduler.set_timesteps(8)
        sample = torch.randint(0, 100, (4, 16))
        logits = torch.randn(4, 16, 100)
        out = scheduler._step_correct(logits, step_index=2, sample=sample)
        changed = (out.prev_sample != sample).sum(dim=-1)
        self.assertTrue(torch.all(changed <= k))
        self.assertTrue(torch.all(out.committed_mask.sum(dim=-1) == k))

    def test_step_correct_return_tuple(self):
        scheduler = self.get_scheduler(corrector_steps=1)
        scheduler.set_timesteps(8)
        sample = torch.randint(0, 100, (1, 16))
        logits = torch.randn(1, 16, 100)
        out = scheduler._step_correct(logits, step_index=2, sample=sample, return_dict=False)
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 6)
        self.assertIsNone(out[3])
        self.assertIsNone(out[-1])

    def test_corrector_is_independent_of_previous_predictor_calls(self):
        scheduler = self.get_scheduler(corrector_steps=1, corrector_k=2)
        scheduler.set_timesteps(8)
        sample = torch.randint(0, 100, (2, 16))
        logits = torch.randn(2, 16, 100)

        fresh = scheduler._step_correct(
            logits, step_index=2, sample=sample, generator=torch.Generator().manual_seed(0)
        )
        scheduler.step(logits, 5, sample)
        advanced = scheduler._step_correct(
            logits, step_index=2, sample=sample, generator=torch.Generator().manual_seed(0)
        )
        self.assertTrue(torch.equal(fresh.prev_sample, advanced.prev_sample))

    def test_step_correct_on_final_timestep(self):
        # At the final grid point alpha_s = 1, the uniform noise term vanishes so resampled positions draw purely
        # from the denoiser distribution while unselected positions stay fixed.
        scheduler = self.get_scheduler(num_inference_steps=4, corrector_steps=1, corrector_k=2)
        scheduler.set_timesteps(4)
        sample = torch.zeros((2, 8), dtype=torch.long)
        logits = torch.full((2, 8, 16), -20.0)
        logits[:, :, 7] = 20.0

        out = scheduler._step_correct(
            logits, step_index=len(scheduler.timesteps) - 1, sample=sample, generator=torch.Generator().manual_seed(0)
        )
        self.assertTrue(torch.equal(out.committed_mask.sum(dim=-1), torch.full((2,), 2, dtype=torch.long)))
        self.assertTrue(bool((out.prev_sample[out.committed_mask] == 7).all()))
        self.assertTrue(bool((out.prev_sample[~out.committed_mask] == 0).all()))
        torch.testing.assert_close(out.sampled_probs[out.committed_mask], torch.ones(4, dtype=torch.float64))
