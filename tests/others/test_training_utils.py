# coding=utf-8
# Copyright 2026 HuggingFace Inc.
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

import pytest

from diffusers.training_utils import find_nearest_bucket


class TestFindNearestBucket:
    @pytest.mark.parametrize(
        ("height", "width", "expected"),
        [
            (1024, 1024, 1),
            (1024, 1030, 1),
            (512, 512, 0),
        ],
    )
    def test_mixed_bucket_sizes(self, height, width, expected):
        buckets = [(512, 512), (1024, 1024)]
        assert find_nearest_bucket(height, width, buckets) == expected

    @pytest.mark.parametrize(
        ("height", "width", "expected"),
        [
            # Buckets of the same shape but different sizes: pick the closest pixel count instead of the smallest one.
            (1024, 1540, 1),
            (1024, 1536, 1),
            (768, 1152, 0),
        ],
    )
    def test_same_aspect_ratio_prefers_closest_size(self, height, width, expected):
        buckets = [(768, 512), (1536, 1024)]
        assert find_nearest_bucket(height, width, buckets) == expected

    def test_aspect_ratio_is_not_biased_by_bucket_size(self):
        # 1024x1030 is almost square, so both square buckets have the same aspect-ratio distance. The larger one is
        # the closest match by size and must not lose only because its dimensions are larger.
        buckets = [(512, 512), (1024, 1024)]
        assert find_nearest_bucket(1024, 1030, buckets) == 1

    def test_closest_aspect_ratio_wins(self):
        buckets = [(1024, 768), (768, 1024), (1024, 1024)]
        assert find_nearest_bucket(1000, 750, buckets) == 0
        assert find_nearest_bucket(750, 1000, buckets) == 1
        assert find_nearest_bucket(1010, 1010, buckets) == 2

    def test_relative_aspect_ratio_not_absolute_difference(self):
        # A 1000x1000 image crops 40% for 600x1000 and 33% for 900x600, so 900x600 wins. Absolute aspect-ratio
        # differences (0.4 vs 0.5) and pixel distances (400 vs 500) would both pick 600x1000 instead.
        buckets = [(600, 1000), (900, 600)]
        assert find_nearest_bucket(1000, 1000, buckets) == 1

    def test_relative_aspect_ratio_for_non_square_image(self):
        # A 1000x750 image crops 25% for 1024x1024 and 11% for 1536x1024. Distance from the image size alone would
        # pick the smaller square bucket.
        buckets = [(1024, 1024), (1536, 1024)]
        assert find_nearest_bucket(1000, 750, buckets) == 1

    def test_non_square_buckets_with_same_aspect_ratio(self):
        buckets = [(768, 512), (1536, 1024)]
        assert find_nearest_bucket(1536, 1024, buckets) == 1
        assert find_nearest_bucket(768, 512, buckets) == 0
