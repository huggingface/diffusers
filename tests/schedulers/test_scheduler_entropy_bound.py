import unittest

import torch

from diffusers import EntropyBoundScheduler


class EntropyBoundSchedulerTest(unittest.TestCase):
    def get_scheduler(self, **kwargs):
        config = {"entropy_bound": 0.1, "num_inference_steps": 8}
        config.update(kwargs)
        return EntropyBoundScheduler(**config)

    def test_set_timesteps(self):
        scheduler = self.get_scheduler()
        scheduler.set_timesteps(16)
        self.assertEqual(scheduler.num_inference_steps, 16)
        self.assertEqual(len(scheduler.timesteps), 16)
        torch.testing.assert_close(scheduler.timesteps, 1 - torch.arange(16) / 16)

    def test_sampling_logits_required(self):
        scheduler = self.get_scheduler()
        sample = torch.zeros((1, 4), dtype=torch.long)
        logits = torch.randn(1, 4, 8)
        with self.assertRaisesRegex(ValueError, "sampling_logits"):
            scheduler.step(logits, 0, sample)

    def test_a_temperature_that_could_reach_zero_raises(self):
        # The annealed temperature divides the logits, so it must stay positive across the whole schedule.
        # It moves linearly between the two ends, so both have to be bounded: `t_max=0` pins it at zero, and a
        # negative `t_min` crosses zero mid-schedule (t_max=1, t_min=-1, n=4 hits exactly 0.0 on step 2).
        for kwargs in ({"t_max": 0.0, "t_min": 0.0}, {"t_max": -1.0}, {"t_max": 1.0, "t_min": -1.0}):
            with self.assertRaises(ValueError, msg=kwargs):
                EntropyBoundScheduler(**kwargs)

    def test_t_min_zero_stays_positive_across_the_schedule(self):
        # `t_min` is only approached in the limit, so 0 is legal across the schedule.
        scheduler = EntropyBoundScheduler(entropy_bound=0.1, t_max=0.8, t_min=0.0, num_inference_steps=4)
        scheduler.set_timesteps(4)
        sample = torch.arange(6).view(1, 6)
        logits = torch.randn(1, 6, 12, generator=torch.Generator().manual_seed(0))
        for index, temperature in enumerate(scheduler.temperatures):
            out = scheduler.step(logits, index, sample, sampling_logits=logits / temperature)
            self.assertTrue(bool(torch.isfinite(out.pred_logits).all()))
            sample = out.prev_sample

    def test_zero_entropy_positions_accepted(self):
        # Positions with a near-one probability have ~zero entropy and must be accepted.
        scheduler = self.get_scheduler(entropy_bound=0.1)
        sample = torch.randint(0, 10000, (1, 256))
        logits = torch.zeros(1, 256, 10000)
        logits[0, :9, 0] = 1e6  # 9 zero-entropy positions
        out = scheduler.step(logits, step_index=0, sample=sample, sampling_logits=logits / scheduler.temperatures[0])
        self.assertGreaterEqual(out.committed_mask.sum().item(), 9)
        # accepted positions hold the sampled token (token 0 here)
        self.assertTrue((out.prev_sample[0, :9] == 0).all())

    def test_higher_bound_accepts_at_least_as_many(self):
        sample = torch.randint(0, 10000, (1, 256))
        logits = torch.zeros(1, 256, 10000)
        logits[0, 0, 0] = 1.8e1
        logits[0, 1, 1] = 1.45e1
        logits[0, 2, 2] = 1.45e1
        low_scheduler = self.get_scheduler(entropy_bound=1e-2)
        high_scheduler = self.get_scheduler(entropy_bound=1e-1)
        low = low_scheduler.step(logits, 0, sample, sampling_logits=logits / low_scheduler.temperatures[0])
        high = high_scheduler.step(logits, 0, sample, sampling_logits=logits / high_scheduler.temperatures[0])
        self.assertGreaterEqual(high.committed_mask.sum().item(), low.committed_mask.sum().item())

    def test_non_accepted_are_renoised(self):
        scheduler = self.get_scheduler(entropy_bound=1e-3)
        sample = torch.randint(0, 10000, (1, 256))
        logits = torch.zeros(1, 256, 10000)
        logits[0, :5, 0] = 1e6
        out = scheduler.step(logits, step_index=0, sample=sample, sampling_logits=logits / scheduler.temperatures[0])
        # the 5 accepted positions hold token 0, the rest are random (not token 0 almost surely)
        self.assertTrue((out.prev_sample[0, :5] == 0).all())

    def test_step_output_shapes(self):
        scheduler = self.get_scheduler()
        sample = torch.randint(0, 100, (3, 16))
        logits = torch.randn(3, 16, 100)
        out = scheduler.step(logits, step_index=0, sample=sample, sampling_logits=logits / scheduler.temperatures[0])
        self.assertEqual(out.prev_sample.shape, sample.shape)
        self.assertEqual(out.committed_mask.shape, sample.shape)
        self.assertEqual(out.pred_original_sample.shape, sample.shape)
        self.assertEqual(out.sampled_probs.shape, sample.shape)
        self.assertIsNone(out.edited_mask)

    def test_return_tuple_has_fixed_arity(self):
        scheduler = self.get_scheduler()
        sample = torch.randint(0, 100, (1, 16))
        logits = torch.randn(1, 16, 100)
        out = scheduler.step(
            logits,
            step_index=0,
            sample=sample,
            sampling_logits=logits / scheduler.temperatures[0],
            return_dict=False,
        )
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 6)
        self.assertIsNone(out[-1])

    def test_sampled_probs_measured_on_unshaped_distribution(self):
        # `DiscreteSchedulerOutput.sampled_probs` is the confidence under the raw denoiser, not under this
        # scheduler's annealed sampling distribution, so a threshold on it does not move with `t_min`/`t_max`.
        scheduler = self.get_scheduler(t_max=0.5, t_min=0.5)
        sample = torch.randint(0, 64, (2, 16))
        logits = torch.randn(2, 16, 64) * 3.0
        out = scheduler.step(logits, step_index=0, sample=sample, sampling_logits=logits / scheduler.temperatures[0])

        raw_probs = torch.softmax(logits.float(), dim=-1)
        expected = torch.gather(raw_probs, -1, out.pred_original_sample.unsqueeze(-1)).squeeze(-1)
        self.assertTrue(torch.equal(out.sampled_probs, expected))

        annealed_probs = torch.softmax(logits.float() / 0.5, dim=-1)
        annealed = torch.gather(annealed_probs, -1, out.pred_original_sample.unsqueeze(-1)).squeeze(-1)
        self.assertFalse(torch.allclose(out.sampled_probs, annealed))

    def test_temperature_annealing_uses_step_index(self):
        scheduler = self.get_scheduler(num_inference_steps=4, t_max=1.0, t_min=0.2, entropy_bound=0.5)
        sample = torch.zeros((1, 4), dtype=torch.long)
        logits = torch.tensor([[[1.0, 0.0]]]).expand(1, 4, 2)
        for index, temperature, count in [(2, 0.6, 2), (0, 1.0, 1), (3, 0.4, 4)]:
            self.assertAlmostEqual(scheduler.temperatures[index].item(), temperature, places=6)
            output = scheduler.step(
                logits,
                index,
                sample,
                sampling_logits=logits / scheduler.temperatures[index],
                generator=torch.Generator().manual_seed(0),
            )
            torch.testing.assert_close(output.pred_logits, logits / temperature)
            self.assertEqual(output.committed_mask.sum().item(), count)

    def test_final_step_commits_all_tokens(self):
        # Uniform logits have maximum entropy (~log(32) >> 0), so with `entropy_bound=0.0` an intermediate step only
        # accepts a single token per row, whereas the final step must commit every position without renoising.
        scheduler = self.get_scheduler(entropy_bound=0.0, num_inference_steps=4)
        sample = torch.zeros((2, 8), dtype=torch.long)
        logits = torch.zeros((2, 8, 32), dtype=torch.bfloat16)

        scheduler.set_timesteps(4)
        first = scheduler.step(logits, step_index=0, sample=sample, sampling_logits=logits / scheduler.temperatures[0])
        self.assertTrue(torch.equal(first.committed_mask.sum(dim=-1), torch.ones(2, dtype=torch.long)))

        scheduler.set_timesteps(4)
        final = scheduler.step(logits, step_index=3, sample=sample, sampling_logits=logits / scheduler.temperatures[3])
        self.assertTrue(bool(final.committed_mask.all()))
        self.assertTrue(torch.equal(final.prev_sample, final.pred_original_sample))
