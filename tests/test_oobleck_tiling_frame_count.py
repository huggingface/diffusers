"""Regression test for Oobleck VAE tiling dropping latent frames (issue #15376).

Enabling tiling must not change the number of encoded latent frames. Uses small
random-weight components on CPU; no pretrained weights are downloaded.
"""
import unittest

import torch

from diffusers import AutoencoderOobleck


class TestOobleckTilingFrameCount(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.vae = AutoencoderOobleck(
            encoder_hidden_size=6,
            decoder_channels=3,
            decoder_input_channels=3,
        ).eval()

    def _encoded_length(self, num_frames, tiling):
        audio = torch.zeros(1, 2, num_frames * self.vae.hop_length)
        self.vae.enable_tiling() if tiling else self.vae.disable_tiling()
        with torch.no_grad():
            return self.vae.encode(audio).latent_dist.mean.shape[-1]

    def test_tiling_preserves_frame_count(self):
        # The issue's exact reproducer: 1024 frames became 1023 with tiling.
        for num_frames in (512, 768, 1024, 1025, 1500):
            with self.subTest(num_frames=num_frames):
                plain = self._encoded_length(num_frames, tiling=False)
                tiled = self._encoded_length(num_frames, tiling=True)
                self.assertEqual(tiled, plain)
                self.assertEqual(tiled, num_frames)


if __name__ == "__main__":
    unittest.main()
