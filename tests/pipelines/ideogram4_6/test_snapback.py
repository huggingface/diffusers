# Copyright 2026 Ideogram AI and The HuggingFace Team. All rights reserved.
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

import numpy as np
import PIL.Image

from diffusers.pipelines.ideogram4_6.snapback import BLUR, CHANGE_THRESHOLD, FEATHER, diff_snapback
from diffusers.utils import is_opencv_available


def _solid(color, size=(256, 256)):
    return PIL.Image.new("RGB", size, color)


@unittest.skipUnless(is_opencv_available(), "snapback needs opencv")
class DiffSnapbackTests(unittest.TestCase):
    def test_default_parameters(self):
        self.assertEqual((CHANGE_THRESHOLD, BLUR, FEATHER), (15.0, 8.0, 60.0))

    def test_unchanged_pixels_come_back_byte_exact(self):
        reference = PIL.Image.effect_noise((256, 256), 40).convert("RGB")
        output_array = np.asarray(reference, np.int16) + 3
        output_array[64:128, 64:128] = 250
        output = PIL.Image.fromarray(output_array.clip(0, 255).astype(np.uint8))

        snapped = np.asarray(diff_snapback(output, reference))

        self.assertTrue((snapped[200:, 200:] == np.asarray(reference)[200:, 200:]).all())
        self.assertGreater(snapped[90:100, 90:100].mean(), 200)

    def test_identical_output_snaps_back_to_the_reference_exactly(self):
        reference = PIL.Image.effect_noise((128, 96), 50).convert("RGB")

        snapped = diff_snapback(reference.copy(), reference)

        self.assertTrue(np.array_equal(np.asarray(snapped), np.asarray(reference)))

    def test_masked_region_survives_even_without_pixel_change(self):
        reference = _solid((0, 0, 0), size=(64, 64))
        output = _solid((255, 255, 255), size=(64, 64))
        mask = PIL.Image.new("L", (64, 64), 0)
        mask.paste(255, (0, 0, 16, 16))

        snapped = np.asarray(diff_snapback(output, reference, mask, change_thr=1e9, feather=0, shade_match=False))

        self.assertTrue((snapped[:16, :16] == 255).all())
        self.assertTrue((snapped[16:, 16:] == 0).all())

    def test_reference_of_different_size_is_resized_to_the_output(self):
        reference = _solid((10, 10, 10), size=(300, 200))
        output = _solid((10, 10, 10), size=(256, 256))

        self.assertEqual(diff_snapback(output, reference).size, (256, 256))

    def test_change_reference_decouples_detection_from_composite_base(self):
        reference = PIL.Image.effect_noise((256, 256), 60).convert("RGB")
        round_tripped = reference.resize((128, 128), PIL.Image.Resampling.LANCZOS).resize(
            (256, 256), PIL.Image.Resampling.LANCZOS
        )

        snapped = diff_snapback(round_tripped, reference, change_reference=round_tripped)

        self.assertTrue(np.array_equal(np.asarray(snapped), np.asarray(reference)))
