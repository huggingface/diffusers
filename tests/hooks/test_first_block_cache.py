import unittest

import torch

from diffusers import FirstBlockCacheConfig, Flux2Transformer2DModel


class FirstBlockCacheFlux2Tests(unittest.TestCase):
    def test_flux2_first_block_cache_matches_uncached(self):
        torch.manual_seed(0)
        model = Flux2Transformer2DModel(
            patch_size=1,
            in_channels=16,
            num_layers=2,
            num_single_layers=2,
            attention_head_dim=16,
            num_attention_heads=2,
            joint_attention_dim=32,
            timestep_guidance_channels=32,
            mlp_ratio=2.0,
            axes_dims_rope=(8, 8),
        ).eval()
        inputs = {
            "hidden_states": torch.randn(1, 4, 16),
            "encoder_hidden_states": torch.randn(1, 3, 32),
            "timestep": torch.tensor([0.5]),
            "guidance": torch.tensor([1.0]),
            "img_ids": torch.zeros(1, 4, 2),
            "txt_ids": torch.zeros(1, 3, 2),
        }

        with torch.no_grad():
            expected = model(**inputs).sample
            model.enable_cache(FirstBlockCacheConfig(threshold=0.05))
            with model.cache_context("cond"):
                first = model(**inputs).sample
                # identical input: the head residual does not change, so the remaining blocks are skipped
                second = model(**inputs).sample

        self.assertTrue(torch.allclose(first, expected, atol=1e-5))
        self.assertTrue(torch.allclose(second, expected, atol=1e-5))
