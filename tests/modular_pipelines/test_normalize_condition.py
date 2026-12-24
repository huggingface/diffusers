# Copyright 2026 The HuggingFace Team. All rights reserved.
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

import numpy as np
import PIL.Image
import pytest
import torch

from diffusers.modular_pipelines import InputParam
from diffusers.modular_pipelines.modular_pipeline_utils import normalize_condition, repeat_tensor_to_batch_size


# `normalize_condition` returns a list of items.
#   without `condition_multiple`, one item is one value:        cat -> [cat]      [cat, dog] -> [cat, dog]
#   with `condition_multiple`, one item is a list of values:    cat -> [[cat]]    [cat, dog] -> [[cat, dog]]

# three different images
cat = PIL.Image.new("RGB", (8, 8), "red")
dog = PIL.Image.new("RGB", (8, 8), "green")
bird = PIL.Image.new("RGB", (8, 8), "blue")


class TestSingleValueCondition:
    # One item is one image.
    inputs = [InputParam("image", condition_type="image")]

    def test_single_value(self):
        # cat -> [cat]
        assert normalize_condition(self.inputs, "image", cat) == [cat]

    def test_list(self):
        # [cat, dog] -> [cat, dog]
        # [cat] -> [cat]
        assert normalize_condition(self.inputs, "image", [cat, dog]) == [cat, dog]
        assert normalize_condition(self.inputs, "image", [cat]) == [cat]

    def test_nested_list_is_an_error(self):
        # [[cat], [dog]] -> error: a list of lists is only for `condition_multiple`
        with pytest.raises(ValueError, match="takes one image per prompt"):
            normalize_condition(self.inputs, "image", [[cat], [dog]])

    def test_empty_list_is_an_error(self):
        # [] -> error
        with pytest.raises(ValueError, match="takes one image per prompt"):
            normalize_condition(self.inputs, "image", [])

    def test_wrong_type_is_an_error(self):
        # "cat.png" -> error: a path is not an image
        with pytest.raises(ValueError, match="Got str"):
            normalize_condition(self.inputs, "image", "cat.png")

    def test_none(self):
        # None -> None
        assert normalize_condition(self.inputs, "image", None) is None


class TestMultipleValueCondition:
    # One item is a list of images.
    inputs = [InputParam("image", condition_type="image", condition_multiple=True)]

    def test_single_value(self):
        # cat -> [[cat]]
        assert normalize_condition(self.inputs, "image", cat) == [[cat]]

    def test_flat_list_is_one_item(self):
        # [cat, dog] -> [[cat, dog]]
        # A flat list is always ONE item, never one item per image.
        assert normalize_condition(self.inputs, "image", [cat, dog]) == [[cat, dog]]

    def test_list_of_lists(self):
        # [[cat], [dog]] -> [[cat], [dog]]
        # [[cat, dog], [bird]] -> [[cat, dog], [bird]]    the lists can have different lengths
        # [[cat, dog]] -> [[cat, dog]]
        assert normalize_condition(self.inputs, "image", [[cat], [dog]]) == [[cat], [dog]]
        assert normalize_condition(self.inputs, "image", [[cat, dog], [bird]]) == [[cat, dog], [bird]]
        assert normalize_condition(self.inputs, "image", [[cat, dog]]) == [[cat, dog]]

    def test_mixing_values_and_lists_is_an_error(self):
        # [cat, [dog, bird]] -> error
        with pytest.raises(ValueError, match="cannot mix images and lists"):
            normalize_condition(self.inputs, "image", [cat, [dog, bird]])

    def test_empty_lists_are_an_error(self):
        # [] -> error
        # [[cat], []] -> error
        with pytest.raises(ValueError, match="takes a list of images per prompt"):
            normalize_condition(self.inputs, "image", [])
        with pytest.raises(ValueError, match="takes a list of images per prompt"):
            normalize_condition(self.inputs, "image", [[cat], []])


class TestImageTensorsAndArrays:
    # The number of dimensions decides how a tensor or array is read:
    #   2D (height, width)                     one image
    #   3D (channel, height, width)            one image
    #   4D (batch, channel, height, width)     a list of images
    # Arrays put the channel last: (height, width, channel) and (batch, height, width, channel).
    single = [InputParam("image", condition_type="image")]
    multiple = [InputParam("image", condition_type="image", condition_multiple=True)]

    def test_2d_and_3d_are_one_image(self):
        # (3, 8, 8) -> [(3, 8, 8)]
        # (8, 8) -> [(8, 8)]
        for image in (torch.rand(3, 8, 8), torch.rand(8, 8), np.zeros((8, 8, 3)), np.zeros((8, 8))):
            items = normalize_condition(self.single, "image", image)
            assert len(items) == 1 and items[0] is image

        # Only the number of dimensions is checked, not the layout or the sizes. These are not valid images, but
        # they are 3D, so each is still read as one image:
        # tensor (8, 8, 3) -> [(8, 8, 3)]    channel last, a tensor should be (3, 8, 8)
        # array (3, 8, 8) -> [(3, 8, 8)]     channel first, an array should be (8, 8, 3)
        # tensor (7, 8, 8) -> [(7, 8, 8)]    7 channels
        for image in (torch.rand(8, 8, 3), np.zeros((3, 8, 8)), torch.rand(7, 8, 8)):
            items = normalize_condition(self.single, "image", image)
            assert len(items) == 1 and items[0] is image

    def test_4d_is_a_list_of_images(self):
        # (2, 3, 8, 8) -> [(3, 8, 8), (3, 8, 8)]
        # (1, 3, 8, 8) -> [(3, 8, 8)]
        for images in (torch.rand(2, 3, 8, 8), np.zeros((2, 8, 8, 3))):
            items = normalize_condition(self.single, "image", images)
            assert len(items) == 2 and all(item.ndim == 3 for item in items)
        items = normalize_condition(self.single, "image", torch.rand(1, 3, 8, 8))
        assert len(items) == 1 and items[0].shape == (3, 8, 8)

    def test_list_of_3d(self):
        # [(3, 8, 8), (3, 8, 8)] -> [(3, 8, 8), (3, 8, 8)]
        items = normalize_condition(self.single, "image", [torch.rand(3, 8, 8), torch.rand(3, 8, 8)])
        assert len(items) == 2 and all(item.ndim == 3 for item in items)

    def test_4d_with_condition_multiple_is_one_item(self):
        # (2, 3, 8, 8) -> [[(3, 8, 8), (3, 8, 8)]]
        # A 4D tensor is a flat list. There is no tensor form of a list of lists.
        items = normalize_condition(self.multiple, "image", torch.rand(2, 3, 8, 8))
        assert len(items) == 1 and len(items[0]) == 2 and all(image.ndim == 3 for image in items[0])

    def test_other_dimensions_are_an_error(self):
        # (8,) -> error
        # (1, 2, 3, 8, 8) -> error, with or without `condition_multiple`
        with pytest.raises(ValueError, match="Got 1D Tensor"):
            normalize_condition(self.single, "image", torch.rand(8))
        with pytest.raises(ValueError, match="Got 5D Tensor"):
            normalize_condition(self.single, "image", torch.rand(1, 2, 3, 8, 8))
        with pytest.raises(ValueError, match="Got 5D Tensor"):
            normalize_condition(self.multiple, "image", torch.rand(1, 2, 3, 8, 8))

    def test_list_of_4d_is_deprecated(self):
        # [(1, 3, 8, 8), (1, 3, 8, 8)] -> [(3, 8, 8), (3, 8, 8)], with a deprecation warning
        with pytest.warns(FutureWarning, match="list of 4d tensors or arrays is deprecated"):
            items = normalize_condition(self.single, "image", [torch.rand(1, 3, 8, 8), torch.rand(1, 3, 8, 8)])
        assert len(items) == 2 and all(item.ndim == 3 for item in items)

    def test_mask_follows_the_same_rule(self):
        # (8, 8) -> [(8, 8)]
        # (2, 1, 8, 8) -> [(1, 8, 8), (1, 8, 8)]
        inputs = [InputParam("mask_image", condition_type="mask")]
        assert len(normalize_condition(inputs, "mask_image", torch.rand(8, 8))) == 1
        assert len(normalize_condition(inputs, "mask_image", torch.rand(2, 1, 8, 8))) == 2


class TestVideoCondition:
    # One video is a list of frames, or a tensor or array with a frame dimension:
    #   list of PIL images                              one video
    #   4D (frames, channel, height, width)             one video
    #   5D (batch, frames, channel, height, width)      a list of videos
    inputs = [InputParam("video", condition_type="video")]
    frames = [cat, dog, bird]

    def test_list_of_frames_is_one_video(self):
        # [cat, dog, bird] -> [[cat, dog, bird]]
        assert normalize_condition(self.inputs, "video", self.frames) == [self.frames]

    def test_list_of_lists_of_frames_is_a_list_of_videos(self):
        # [[cat, dog, bird], [cat, dog, bird]] -> [[cat, dog, bird], [cat, dog, bird]]
        videos = [self.frames, self.frames]
        assert normalize_condition(self.inputs, "video", videos) == videos

    def test_4d_is_one_video(self):
        # (4, 3, 8, 8) -> [(4, 3, 8, 8)]
        video = torch.rand(4, 3, 8, 8)
        items = normalize_condition(self.inputs, "video", video)
        assert len(items) == 1 and items[0] is video

    def test_5d_is_a_list_of_videos(self):
        # (2, 4, 3, 8, 8) -> [(4, 3, 8, 8), (4, 3, 8, 8)]
        items = normalize_condition(self.inputs, "video", torch.rand(2, 4, 3, 8, 8))
        assert len(items) == 2 and all(item.ndim == 4 for item in items)

    def test_single_image_is_not_a_video(self):
        # cat -> error: a one-frame video is [cat]
        with pytest.raises(ValueError, match="takes one video per prompt"):
            normalize_condition(self.inputs, "video", cat)


class TestTextAndAudioConditions:
    def test_text(self):
        # "a cat" -> ["a cat"]
        # ["a cat", "a dog"] -> ["a cat", "a dog"]
        inputs = [InputParam("prompt", condition_type="text")]
        assert normalize_condition(inputs, "prompt", "a cat") == ["a cat"]
        assert normalize_condition(inputs, "prompt", ["a cat", "a dog"]) == ["a cat", "a dog"]

    def test_text_rejects_other_types(self):
        # ["a cat", 3] -> error
        inputs = [InputParam("prompt", condition_type="text")]
        with pytest.raises(ValueError, match="takes one text per prompt"):
            normalize_condition(inputs, "prompt", ["a cat", 3])

    def test_audio(self):
        # clip -> [clip]
        # [clip, clip] -> [clip, clip]
        # A tensor or array is always one clip, whatever its shape.
        inputs = [InputParam("audio", condition_type="audio")]
        clip = torch.rand(2, 100)
        assert len(normalize_condition(inputs, "audio", clip)) == 1
        assert len(normalize_condition(inputs, "audio", [clip, clip])) == 2


class TestDeclaration:
    def test_name_must_be_declared(self):
        # `mask_image` is not in `inputs`
        inputs = [InputParam("image", condition_type="image")]
        with pytest.raises(ValueError, match="`mask_image` is not a declared condition"):
            normalize_condition(inputs, "mask_image", cat)

    def test_input_must_declare_a_condition_type(self):
        # `image` is in `inputs`, without a `condition_type`
        with pytest.raises(ValueError, match="`image` is not a declared condition"):
            normalize_condition([InputParam("image")], "image", cat)

    def test_condition_type_must_be_known(self):
        with pytest.raises(ValueError, match="unknown `condition_type`"):
            InputParam("image", condition_type="picture")

    def test_condition_multiple_needs_a_condition_type(self):
        with pytest.raises(ValueError, match="sets `condition_multiple` but is not a condition"):
            InputParam("image", condition_multiple=True)


# `repeat_tensor_to_batch_size` maps the items to the batch: 1 item is shared by all prompts, otherwise there is one
# item per prompt. Each item is then repeated for `num_images_per_prompt`.
class TestRepeatToBatchSize:
    def test_one_item_is_shared_by_all_prompts(self):
        # 2 prompts, 2 images per prompt
        #   [a]        -> [a, a, a, a]
        tensor = torch.tensor([[1.0, 2.0]])
        out = repeat_tensor_to_batch_size("image_latents", tensor, batch_size=2, num_images_per_prompt=2)
        assert out.tolist() == [[1.0, 2.0]] * 4
        assert repeat_tensor_to_batch_size("lengths", [7], batch_size=2, num_images_per_prompt=2) == [7, 7, 7, 7]

    def test_one_item_per_prompt(self):
        # 2 prompts, 2 images per prompt
        #   [a, b]     -> [a, a, b, b]
        tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        out = repeat_tensor_to_batch_size("image_latents", tensor, batch_size=2, num_images_per_prompt=2)
        assert out.tolist() == [[1.0, 2.0], [1.0, 2.0], [3.0, 4.0], [3.0, 4.0]]
        assert repeat_tensor_to_batch_size("lengths", [7, 9], batch_size=2, num_images_per_prompt=2) == [7, 7, 9, 9]

    def test_list_entries_can_be_anything(self):
        # the entries of a list are repeated as they are, e.g. tensors of different sizes
        short, long = torch.zeros(3, 4), torch.zeros(5, 4)
        out = repeat_tensor_to_batch_size("reference_latents", [short, long], batch_size=2, num_images_per_prompt=2)
        assert [entry.shape[0] for entry in out] == [3, 3, 5, 5]
        assert out[0] is short and out[1] is short

    def test_any_other_count_is_an_error(self):
        # 2 prompts
        #   [a, b, c]  -> error
        #   []         -> error
        for value in (torch.zeros(3, 2), [7, 8, 9], []):
            with pytest.raises(ValueError, match="Pass batch size 1 .shared by all prompts. or 2 .one per prompt."):
                repeat_tensor_to_batch_size("image_latents", value, batch_size=2)

    def test_not_a_tensor_or_a_list_is_an_error(self):
        with pytest.raises(ValueError, match="must be a tensor or a list"):
            repeat_tensor_to_batch_size("image_latents", (7, 9), batch_size=2)
