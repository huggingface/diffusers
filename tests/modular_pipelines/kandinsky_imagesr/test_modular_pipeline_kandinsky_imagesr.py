# Copyright 2026 The Kandinsky Team and The HuggingFace Team. All rights reserved.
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
import torch
from PIL import Image

from diffusers.modular_pipelines import (
    KandinskyImageSRBlocks,
    KandinskyImageSRFlashBlocks,
    KandinskyImageSRFlashModularPipeline,
    KandinskyImageSRModularPipeline,
)

from ..testing_utils import (
    BaseModularPipelineTesterConfig,
    ModularLoadingTesterMixin,
    ModularMemoryTesterMixin,
    ModularPipelineTesterMixin,
    ModularWorkflowTesterMixin,
)


class KandinskyImageSRModularPipelineTesterConfig(BaseModularPipelineTesterConfig):
    pipeline_class = KandinskyImageSRModularPipeline
    pipeline_blocks_class = KandinskyImageSRBlocks
    # The tiny VAE downsamples 2x and the transformer is baked for 8-latent tiles, so the pipeline tiles at 16 pixels.
    pretrained_model_name_or_path = "kandinskylab/tiny-kandinsky-imagesr-modular"
    params = frozenset(["image", "upscale_factor", "creativity", "one_step_t", "overlap"])
    batch_params = frozenset(["image"])
    optional_params = frozenset(["output_type"])
    # The 8x12 input at 2x is two 8-pixel low-resolution tiles side by side, each an 8x8 grid of 4-channel latents.
    expected_latents_shape = (2, 4, 8, 8)
    expected_workflow_defaults = {
        None: {
            "components": {
                "vae": "AutoencoderKL",
                "image_processor": "VaeImageProcessor",
                "transformer": "KandinskyImageSRTransformer3DModel",
                "scheduler": "FlowMatchEulerDiscreteScheduler",
            },
            "configs": {"wavelet_correction": False},
            "required_inputs": ["image"],
            "inputs": {
                "upscale_factor": 4,
                "overlap": 0.25,
                "creativity": 4,
                "one_step_t": None,
                "output_type": "pil",
            },
            "component_configs": {"image_processor": {"do_resize": False, "do_normalize": False}},
        },
    }

    def get_dummy_inputs(self, seed=0):
        return {
            "image": torch.rand((3, 8, 12), generator=self.get_generator(seed)),
            "upscale_factor": 2,
            "output_type": "pt",
        }


class KandinskyImageSRSingleStepTesterMixin(ModularPipelineTesterMixin):
    def test_wavelet_correction(self):
        pipe = self.get_pipeline()
        inputs = self.get_dummy_inputs()
        default = pipe(**inputs, output="images")
        pipe.update_components(wavelet_correction=not pipe.config.wavelet_correction)
        toggled = pipe(**inputs, output="images")
        assert not torch.allclose(default, toggled)

    @pytest.mark.skip(reason="A single flow step without a denoising loop; `insert_step_callback` is not supported.")
    def test_step_callback(self):
        pass

    @pytest.mark.skip(reason="A single flow step without a denoising loop; `insert_step_callback` is not supported.")
    def test_step_callback_early_stop(self):
        pass


class TestKandinskyImageSRModularPipelineFast(
    KandinskyImageSRModularPipelineTesterConfig, KandinskyImageSRSingleStepTesterMixin
):
    @pytest.mark.parametrize("upscale_factor", [1, 2, 4])
    @pytest.mark.parametrize("shape", [(3, 8, 12), (3, 5, 7), (3, 1, 1)], ids=["two-tiles", "odd", "one-pixel"])
    def test_output_size(self, shape, upscale_factor):
        # Inputs smaller than a tile or with sides that are not a multiple of it are padded and cropped back.
        pipe = self.get_pipeline()
        image = torch.rand(shape, generator=self.get_generator(0))
        images = pipe(image=image, upscale_factor=upscale_factor, output_type="pt", output="images")
        assert images.shape == (1, 3, shape[1] * upscale_factor, shape[2] * upscale_factor)
        assert torch.isfinite(images).all()

    def test_creativity_preset_matches_one_step_t(self):
        pipe = self.get_pipeline()
        inputs = self.get_dummy_inputs()
        # Level 4 is the default for every scale; at 2x it is t = 0.15.
        default = pipe(**inputs, output="images")
        by_level = pipe(**inputs, creativity=4, output="images")
        by_value = pipe(**inputs, one_step_t=0.15, output="images")
        overridden = pipe(**inputs, creativity=0, one_step_t=0.15, output="images")
        other_level = pipe(**inputs, creativity=8, output="images")
        assert torch.equal(default, by_level)
        assert torch.equal(default, by_value)
        assert torch.equal(default, overridden)
        assert not torch.equal(default, other_level)

    def test_mixed_sizes_as_pil(self):
        pipe = self.get_pipeline()
        images = pipe(image=[Image.new("RGB", (12, 8)), Image.new("RGB", (8, 8))], upscale_factor=2, output="images")
        assert [image.size for image in images] == [(24, 16), (16, 16)]

    @pytest.mark.parametrize(
        ("arguments", "match"),
        [
            pytest.param({"creativity": 9}, "`creativity` must be", id="creativity-out-of-range"),
            pytest.param({"creativity": 4.0}, "`creativity` must be", id="creativity-not-int"),
            pytest.param({"one_step_t": 0.16}, "`one_step_t` must be", id="one-step-t-not-baked"),
            pytest.param({"upscale_factor": 3}, "`upscale_factor` must be", id="upscale-factor-unsupported"),
            # Without overlap the zero-weight first row and column of every inner tile would stay uncovered.
            pytest.param({"overlap": 0.0}, "`overlap` must be", id="overlap-zero"),
            pytest.param({"output_type": "latent"}, "`output_type` must be", id="output-type-unsupported"),
            pytest.param(
                {"image": [torch.zeros((3, 8, 12)), torch.zeros((3, 8, 8))]},
                "different sizes",
                id="mixed-sizes-as-tensor",
            ),
        ],
    )
    def test_rejects_invalid_inputs(self, arguments, match):
        pipe = self.get_pipeline()
        with pytest.raises(ValueError, match=match):
            pipe(**{**self.get_dummy_inputs(), **arguments}, output="images")


class TestKandinskyImageSRModularPipelineLoading(
    KandinskyImageSRModularPipelineTesterConfig, ModularLoadingTesterMixin
):
    pass


class TestKandinskyImageSRModularPipelineWorkflow(
    KandinskyImageSRModularPipelineTesterConfig, ModularWorkflowTesterMixin
):
    pass


class TestKandinskyImageSRModularPipelineMemory(KandinskyImageSRModularPipelineTesterConfig, ModularMemoryTesterMixin):
    pass


class KandinskyImageSRFlashModularPipelineTesterConfig(KandinskyImageSRModularPipelineTesterConfig):
    pipeline_class = KandinskyImageSRFlashModularPipeline
    pipeline_blocks_class = KandinskyImageSRFlashBlocks
    pretrained_model_name_or_path = "kandinskylab/tiny-kandinsky-imagesr-flash-modular"
    # The VAE uses two tiles along the width, but the transformer sees one padded 31 x 34 token grid.
    expected_latents_shape = (1, 4, 62, 68)
    expected_workflow_defaults = {
        None: {
            **KandinskyImageSRModularPipelineTesterConfig.expected_workflow_defaults[None],
            "configs": {"wavelet_correction": True},
        }
    }

    def get_dummy_inputs(self, seed=0):
        inputs = super().get_dummy_inputs(seed)
        inputs["image"] = torch.rand((3, 8, 67), generator=self.get_generator(seed))
        return inputs


class TestKandinskyImageSRFlashModularPipelineFast(
    KandinskyImageSRFlashModularPipelineTesterConfig, KandinskyImageSRSingleStepTesterMixin
):
    pass


class TestKandinskyImageSRFlashModularPipelineLoading(
    KandinskyImageSRFlashModularPipelineTesterConfig, ModularLoadingTesterMixin
):
    pass


class TestKandinskyImageSRFlashModularPipelineWorkflow(
    KandinskyImageSRFlashModularPipelineTesterConfig, ModularWorkflowTesterMixin
):
    pass


class TestKandinskyImageSRFlashModularPipelineMemory(
    KandinskyImageSRFlashModularPipelineTesterConfig, ModularMemoryTesterMixin
):
    pass
