from dataclasses import dataclass

import torch

from ..utils import BaseOutput


@dataclass
class AutoencoderKLOutput(BaseOutput):
    """
    Output of AutoencoderKL encoding method.

    Args:
        latent_dist (`DiagonalGaussianDistribution`):
            Encoded outputs of `Encoder` represented as the mean and logvar of `DiagonalGaussianDistribution`.
            `DiagonalGaussianDistribution` allows for sampling latents from the distribution.
    """

    latent_dist: "DiagonalGaussianDistribution"  # noqa: F821


@dataclass
class Transformer2DModelOutput(BaseOutput):
    """
    The output of [`Transformer2DModel`].

    Args:
        sample (`torch.Tensor` of shape `(batch_size, num_channels, height, width)` or `(batch size, num_vector_embeds - 1, num_latent_pixels)` if [`Transformer2DModel`] is discrete):
            The hidden states output conditioned on the `encoder_hidden_states` input. If discrete, returns probability
            distributions for the unnoised latent pixels.
    """

    sample: "torch.Tensor"  # noqa: F821


@dataclass(frozen=True)
class TransformerBlockOutput:
    """
    The output of a transformer block.

    Iterates as `(hidden_states, encoder_hidden_states)`, so `hidden_states, encoder_hidden_states = block(...)` works
    for every block regardless of how many streams it carries.

    Args:
        hidden_states (`torch.Tensor`):
            The main (image or video) stream.
        encoder_hidden_states (`torch.Tensor`, *optional*):
            The text stream, for dual-stream blocks. `None` for single-stream blocks.
    """

    hidden_states: torch.Tensor
    encoder_hidden_states: torch.Tensor | None = None

    def __iter__(self):
        return iter((self.hidden_states, self.encoder_hidden_states))
