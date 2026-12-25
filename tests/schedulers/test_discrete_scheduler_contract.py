import pytest
import torch

from diffusers import (
    BlockRefinementScheduler,
    DiscreteDDIMScheduler,
    EntropyBoundScheduler,
    UniformRefinementScheduler,
)
from diffusers.schedulers.scheduling_utils import DiscreteSchedulerOutput


BATCH_SIZE, SEQ_LEN, VOCAB_SIZE, NUM_STEPS = 2, 8, 16, 4
MASK_TOKEN_ID = VOCAB_SIZE - 1


def _uniform_sample() -> torch.LongTensor:
    """A canvas for the uniform corruption process: every position holds a real token."""
    return torch.arange(BATCH_SIZE * SEQ_LEN).remainder(VOCAB_SIZE - 1).view(BATCH_SIZE, SEQ_LEN)


def _absorbing_sample() -> torch.LongTensor:
    """A canvas for the absorbing (masked) process: every position is still undecided."""
    return torch.full((BATCH_SIZE, SEQ_LEN), MASK_TOKEN_ID, dtype=torch.long)


UNIFORM_SCHEDULERS = [
    pytest.param(DiscreteDDIMScheduler, {}, _uniform_sample, id="discrete_ddim"),
    pytest.param(UniformRefinementScheduler, {}, _uniform_sample, id="uniform_refinement"),
    pytest.param(EntropyBoundScheduler, {}, _uniform_sample, id="entropy_bound"),
]
SCHEDULERS = [
    *UNIFORM_SCHEDULERS,
    pytest.param(BlockRefinementScheduler, {"mask_token_id": MASK_TOKEN_ID}, _absorbing_sample, id="block_refinement"),
]

parametrize_schedulers = pytest.mark.parametrize("scheduler_cls, step_kwargs, make_sample", SCHEDULERS)


def _logits(seed: int = 0) -> torch.Tensor:
    """Denoiser logits, fixed per `seed` so a divergence cannot come from the inputs."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(BATCH_SIZE, SEQ_LEN, VOCAB_SIZE, generator=generator)


@parametrize_schedulers
class TestDiscreteSchedulerContract:
    def _scheduler(self, scheduler_cls, num_inference_steps: int = NUM_STEPS):
        scheduler = scheduler_cls()
        scheduler.set_timesteps(num_inference_steps)
        return scheduler

    def test_explicit_indices(self, scheduler_cls, step_kwargs, make_sample):
        scheduler = self._scheduler(scheduler_cls)
        assert torch.equal(scheduler.timesteps, torch.arange(NUM_STEPS))
        with pytest.raises(ValueError):
            scheduler.set_timesteps(0)
        for invalid in (-1, 0.5):
            with pytest.raises(ValueError, match="step_index"):
                scheduler.step(_logits(), invalid, make_sample(), **step_kwargs)

        def run(index):
            return scheduler.step(
                _logits(), index, make_sample(), generator=torch.Generator().manual_seed(0), **step_kwargs
            )

        first = run(0)
        run(2)
        torch.testing.assert_close(first.prev_sample, run(0).prev_sample)

    # --- The output contract ---

    def test_step_returns_the_shared_output(self, scheduler_cls, step_kwargs, make_sample):
        scheduler = self._scheduler(scheduler_cls)
        sample = make_sample()
        logits = _logits()

        output = scheduler.step(logits, scheduler.timesteps[0], sample, **step_kwargs)

        assert isinstance(output, DiscreteSchedulerOutput)
        for field in ("prev_sample", "pred_original_sample"):
            tokens = getattr(output, field)
            assert tokens.shape == sample.shape, field
            assert tokens.dtype == torch.long, field
        assert output.sampled_probs.shape == sample.shape
        assert output.sampled_probs.is_floating_point()
        assert output.pred_logits.shape == logits.shape
        assert output.committed_mask.shape == sample.shape
        assert output.committed_mask.dtype == torch.bool
        # `edited_mask` is the one optional field: only editing schedulers populate it.
        assert output.edited_mask is None or (
            output.edited_mask.shape == sample.shape and output.edited_mask.dtype == torch.bool
        )

    def test_step_returns_a_fixed_arity_tuple(self, scheduler_cls, step_kwargs, make_sample):
        """`return_dict=False` always yields all six fields, `edited_mask` included, so indices never shift."""
        scheduler = self._scheduler(scheduler_cls)
        sample = make_sample()
        logits = _logits()

        # Seeded per call: these schedulers draw, so only a fixed generator makes the two comparable.
        as_tuple = scheduler.step(
            logits,
            scheduler.timesteps[0],
            sample,
            **step_kwargs,
            generator=torch.Generator().manual_seed(0),
            return_dict=False,
        )
        scheduler.set_timesteps(NUM_STEPS)
        as_output = scheduler.step(
            logits, scheduler.timesteps[0], sample, **step_kwargs, generator=torch.Generator().manual_seed(0)
        )

        assert isinstance(as_tuple, tuple)
        assert len(as_tuple) == 6
        for value, field in zip(as_tuple, as_output.__dataclass_fields__, strict=True):
            torch.testing.assert_close(value, getattr(as_output, field))

    def test_sampled_probs_come_from_the_unmodified_distribution(self, scheduler_cls, step_kwargs, make_sample):
        """
        Confidence is the probability of the drawn token under the raw denoiser distribution.

        This is what makes a confidence threshold portable between schedulers and independent of whatever
        temperature / top-k / top-p the scheduler drew with.
        """
        scheduler = self._scheduler(scheduler_cls)
        logits = _logits()

        output = scheduler.step(
            logits,
            scheduler.timesteps[0],
            make_sample(),
            sampling_logits=logits / 0.3,
            generator=torch.Generator().manual_seed(0),
            **step_kwargs,
        )

        torch.testing.assert_close(output.pred_logits, logits / 0.3)
        expected = torch.softmax(logits.float(), dim=-1).gather(-1, output.pred_original_sample[..., None])
        torch.testing.assert_close(output.sampled_probs, expected.squeeze(-1))

    # --- Interchangeability ---

    def test_interleaved_blocks_match_isolated_runs(self, scheduler_cls, step_kwargs, make_sample):
        def denoise(scheduler, seed):
            generator = torch.Generator().manual_seed(seed)
            sample = make_sample()
            committed = torch.zeros_like(sample, dtype=torch.bool)
            for index in range(NUM_STEPS):
                logits = _logits(seed + index)
                logits[..., MASK_TOKEN_ID] = -torch.inf
                kwargs = dict(step_kwargs)
                if isinstance(scheduler, UniformRefinementScheduler):
                    kwargs["committed"] = committed
                output = scheduler.step(logits, index, sample, generator=generator, **kwargs)
                if isinstance(scheduler, (BlockRefinementScheduler, UniformRefinementScheduler)):
                    assert not (committed & output.committed_mask).any()
                    torch.testing.assert_close(output.prev_sample[committed], sample[committed])
                    committed = committed | output.committed_mask
                    assert (committed.sum(-1) == (index + 1) * SEQ_LEN // NUM_STEPS).all()
                elif index == NUM_STEPS - 1:
                    torch.testing.assert_close(output.prev_sample, output.pred_original_sample)
                sample = output.prev_sample
                yield sample
            assert not (sample == MASK_TOKEN_ID).any()

        expected = [list(denoise(self._scheduler(scheduler_cls), seed)) for seed in (0, 41)]
        shared = self._scheduler(scheduler_cls)
        streams = [denoise(shared, seed) for seed in (0, 41)]
        for index, pair in enumerate(zip(*streams, strict=True)):
            for actual, reference in zip(pair, expected, strict=True):
                torch.testing.assert_close(actual, reference[index])


@pytest.mark.parametrize("scheduler_cls, step_kwargs, make_sample", UNIFORM_SCHEDULERS)
def test_stepping_past_the_schedule_raises(scheduler_cls, step_kwargs, make_sample):
    """Uniform schedulers advance through a finite schedule and must raise rather than silently overrunning."""
    scheduler = scheduler_cls()
    scheduler.set_timesteps(2)
    sample = make_sample()
    for index, timestep in enumerate(scheduler.timesteps):
        sample = scheduler.step(_logits(index), timestep, sample).prev_sample
    with pytest.raises(ValueError, match="step_index"):
        scheduler.step(_logits(), 2, sample)
