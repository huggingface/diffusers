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

import gc
from pathlib import Path

import pytest
import torch
from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

from diffusers import (
    AutoPipelineForImage2Image,
    AutoPipelineForInpainting,
    AutoPipelineForText2Image,
    ControlNetModel,
    DiffusionPipeline,
)
from diffusers.pipelines.auto_pipeline import (
    AUTO_CONDITION2VIDEO_PIPELINES_MAPPING,
    AUTO_IMAGE2IMAGE_PIPELINES_MAPPING,
    AUTO_INPAINT_PIPELINES_MAPPING,
    AUTO_TEXT2IMAGE_PIPELINES_MAPPING,
    _get_model,
)

from ..testing_utils import slow


class TestAutoPipelineFast:
    @pytest.fixture
    def controlnet(self):
        return ControlNetModel.from_pretrained("hf-internal-testing/tiny-controlnet")

    @pytest.fixture
    def dummy_image_encoder(self):
        torch.manual_seed(0)
        config = CLIPVisionConfig(
            hidden_size=1,
            projection_dim=1,
            num_hidden_layers=1,
            num_attention_heads=1,
            image_size=1,
            intermediate_size=1,
            patch_size=1,
        )
        return CLIPVisionModelWithProjection(config)

    def test_condition2video_mapping(self):
        assert AUTO_CONDITION2VIDEO_PIPELINES_MAPPING["cosmos3-omni"].__name__ == "Cosmos3OmniPipeline"
        assert _get_model("Cosmos3OmniPipeline") == "cosmos3-omni"

    def test_from_pipe_consistent(self):
        pipe = AutoPipelineForText2Image.from_pretrained(
            "hf-internal-testing/tiny-stable-diffusion-torch", requires_safety_checker=False
        )
        original_config = dict(pipe.config)

        pipe = AutoPipelineForImage2Image.from_pipe(pipe)
        assert dict(pipe.config) == original_config

        pipe = AutoPipelineForText2Image.from_pipe(pipe)
        assert dict(pipe.config) == original_config

    def test_from_pipe_override(self):
        pipe = AutoPipelineForText2Image.from_pretrained(
            "hf-internal-testing/tiny-stable-diffusion-torch", requires_safety_checker=False
        )

        pipe = AutoPipelineForImage2Image.from_pipe(pipe, requires_safety_checker=True)
        assert pipe.config.requires_safety_checker is True

        pipe = AutoPipelineForText2Image.from_pipe(pipe, requires_safety_checker=True)
        assert pipe.config.requires_safety_checker is True

    def test_from_pipe_consistent_sdxl(self):
        pipe = AutoPipelineForImage2Image.from_pretrained(
            "hf-internal-testing/tiny-stable-diffusion-xl-pipe",
            requires_aesthetics_score=True,
            force_zeros_for_empty_prompt=False,
        )

        original_config = dict(pipe.config)

        pipe = AutoPipelineForText2Image.from_pipe(pipe)
        pipe = AutoPipelineForImage2Image.from_pipe(pipe)

        assert dict(pipe.config) == original_config

    def test_kwargs_local_files_only(self, tmp_path):
        repo = "hf-internal-testing/tiny-stable-diffusion-torch"
        snapshot = Path(DiffusionPipeline.download(repo, cache_dir=tmp_path))

        # edit commit_id to so that it's not the latest commit. It has to stay a syntactically valid commit hash:
        # `refs/main` is read back by `resolve_revision` and passed around as a commit hash.
        new_commit_id = "0" * len(snapshot.name)
        (snapshot.parent.parent / "refs/main").write_text(new_commit_id)
        snapshot.rename(snapshot.with_name(new_commit_id))

        AutoPipelineForText2Image.from_pretrained(repo, cache_dir=tmp_path, local_files_only=True)

    def test_from_pretrained_text2img(self, controlnet):
        repo = "hf-internal-testing/tiny-stable-diffusion-xl-pipe"
        pipe = AutoPipelineForText2Image.from_pretrained(repo)
        assert pipe.__class__.__name__ == "StableDiffusionXLPipeline"

        pipe_control = AutoPipelineForText2Image.from_pretrained(repo, controlnet=controlnet)
        assert pipe_control.__class__.__name__ == "StableDiffusionXLControlNetPipeline"

        pipe_pag = AutoPipelineForText2Image.from_pretrained(repo, enable_pag=True)
        assert pipe_pag.__class__.__name__ == "StableDiffusionXLPAGPipeline"

        pipe_control_pag = AutoPipelineForText2Image.from_pretrained(repo, controlnet=controlnet, enable_pag=True)
        assert pipe_control_pag.__class__.__name__ == "StableDiffusionXLControlNetPAGPipeline"

    @pytest.mark.parametrize(
        "enable_pag, expected_class, expected_control_class",
        [
            (True, "StableDiffusionXLPAGPipeline", "StableDiffusionXLControlNetPAGPipeline"),
            (False, "StableDiffusionXLPipeline", "StableDiffusionXLControlNetPipeline"),
        ],
    )
    def test_from_pipe_pag_text2img(self, controlnet, enable_pag, expected_class, expected_control_class):
        pipe = AutoPipelineForText2Image.from_pretrained("hf-internal-testing/tiny-stable-diffusion-xl-pipe")
        pipe_control = AutoPipelineForText2Image.from_pipe(pipe, controlnet=controlnet, enable_pag=False)
        pipe_control_pag = AutoPipelineForText2Image.from_pipe(pipe, controlnet=controlnet, enable_pag=True)

        for source in (pipe, pipe_control, pipe_control_pag):
            converted = AutoPipelineForText2Image.from_pipe(source, enable_pag=enable_pag)
            if source is pipe:
                assert converted.__class__.__name__ == expected_class
                assert "controlnet" not in converted.components
            else:
                assert converted.__class__.__name__ == expected_control_class
                assert "controlnet" in converted.components

            converted = AutoPipelineForText2Image.from_pipe(source, controlnet=controlnet, enable_pag=enable_pag)
            assert converted.__class__.__name__ == expected_control_class
            assert "controlnet" in converted.components

            converted = AutoPipelineForText2Image.from_pipe(source, controlnet=None, enable_pag=enable_pag)
            assert converted.__class__.__name__ == expected_class
            assert "controlnet" not in converted.components

    @pytest.mark.parametrize(
        "repo",
        [
            "hf-internal-testing/tiny-stable-diffusion-xl-pipe",
            "hf-internal-testing/tiny-stable-diffusion-xl-refiner-pipe",
        ],
    )
    def test_from_pretrained_img2img(self, repo, controlnet):
        pipe = AutoPipelineForImage2Image.from_pretrained(repo)
        assert pipe.__class__.__name__ == "StableDiffusionXLImg2ImgPipeline"

        pipe_control = AutoPipelineForImage2Image.from_pretrained(repo, controlnet=controlnet)
        assert pipe_control.__class__.__name__ == "StableDiffusionXLControlNetImg2ImgPipeline"

        pipe_pag = AutoPipelineForImage2Image.from_pretrained(repo, enable_pag=True)
        assert pipe_pag.__class__.__name__ == "StableDiffusionXLPAGImg2ImgPipeline"

        pipe_control_pag = AutoPipelineForImage2Image.from_pretrained(repo, controlnet=controlnet, enable_pag=True)
        assert pipe_control_pag.__class__.__name__ == "StableDiffusionXLControlNetPAGImg2ImgPipeline"

    @pytest.mark.parametrize(
        "repo",
        [
            "hf-internal-testing/tiny-stable-diffusion-xl-pipe",
            "hf-internal-testing/tiny-stable-diffusion-xl-inpaint-pipe",
        ],
    )
    def test_from_pretrained_inpaint(self, repo):
        pipe = AutoPipelineForInpainting.from_pretrained(repo)
        assert pipe.__class__.__name__ == "StableDiffusionXLInpaintPipeline"

        pipe_pag = AutoPipelineForInpainting.from_pretrained(repo, enable_pag=True)
        assert pipe_pag.__class__.__name__ == "StableDiffusionXLPAGInpaintPipeline"

    @pytest.mark.parametrize(
        "auto_pipeline, expected_class, expected_pag_class",
        [
            (AutoPipelineForImage2Image, "StableDiffusionXLImg2ImgPipeline", "StableDiffusionXLPAGImg2ImgPipeline"),
            (AutoPipelineForInpainting, "StableDiffusionXLInpaintPipeline", "StableDiffusionXLPAGInpaintPipeline"),
        ],
    )
    def test_from_pipe_pag(self, auto_pipeline, expected_class, expected_pag_class):
        pipe = auto_pipeline.from_pretrained("hf-internal-testing/tiny-stable-diffusion-xl-pipe")
        pipe_pag = auto_pipeline.from_pipe(pipe, enable_pag=True)
        assert pipe_pag.__class__.__name__ == expected_pag_class

        pipe = auto_pipeline.from_pipe(pipe, enable_pag=False)
        assert pipe.__class__.__name__ == expected_class

        pipe_pag = auto_pipeline.from_pipe(pipe_pag, enable_pag=True)
        assert pipe_pag.__class__.__name__ == expected_pag_class

        pipe = auto_pipeline.from_pipe(pipe_pag, enable_pag=False)
        assert pipe.__class__.__name__ == expected_class

    def test_from_pipe_pag_new_task(self):
        pipe_pag_text2img = AutoPipelineForText2Image.from_pretrained(
            "hf-internal-testing/tiny-stable-diffusion-xl-pipe", enable_pag=True
        )

        # text2img pag -> inpaint pag
        pipe_pag_inpaint = AutoPipelineForInpainting.from_pipe(pipe_pag_text2img)
        assert pipe_pag_inpaint.__class__.__name__ == "StableDiffusionXLPAGInpaintPipeline"
        # text2img pag -> img2img pag
        pipe_pag_img2img = AutoPipelineForImage2Image.from_pipe(pipe_pag_text2img)
        assert pipe_pag_img2img.__class__.__name__ == "StableDiffusionXLPAGImg2ImgPipeline"

        # inpaint pag -> text2img pag
        pipe_pag_text2img = AutoPipelineForText2Image.from_pipe(pipe_pag_inpaint)
        assert pipe_pag_text2img.__class__.__name__ == "StableDiffusionXLPAGPipeline"
        # inpaint pag -> img2img pag
        pipe_pag_img2img = AutoPipelineForImage2Image.from_pipe(pipe_pag_inpaint)
        assert pipe_pag_img2img.__class__.__name__ == "StableDiffusionXLPAGImg2ImgPipeline"

        # img2img pag -> text2img pag
        pipe_pag_text2img = AutoPipelineForText2Image.from_pipe(pipe_pag_img2img)
        assert pipe_pag_text2img.__class__.__name__ == "StableDiffusionXLPAGPipeline"
        # img2img pag -> inpaint pag
        pipe_pag_inpaint = AutoPipelineForInpainting.from_pipe(pipe_pag_img2img)
        assert pipe_pag_inpaint.__class__.__name__ == "StableDiffusionXLPAGInpaintPipeline"

    @pytest.mark.parametrize(
        "auto_pipeline, expected_class, expected_control_class",
        [
            (AutoPipelineForText2Image, "StableDiffusionPipeline", "StableDiffusionControlNetPipeline"),
            (AutoPipelineForImage2Image, "StableDiffusionImg2ImgPipeline", "StableDiffusionControlNetImg2ImgPipeline"),
            (AutoPipelineForInpainting, "StableDiffusionInpaintPipeline", "StableDiffusionControlNetInpaintPipeline"),
        ],
    )
    def test_from_pipe_controlnet(self, auto_pipeline, expected_class, expected_control_class, controlnet):
        pipe = auto_pipeline.from_pretrained("hf-internal-testing/tiny-stable-diffusion-torch")

        pipe = auto_pipeline.from_pipe(pipe, controlnet=controlnet)
        assert pipe.__class__.__name__ == expected_control_class
        assert "controlnet" in pipe.components

        pipe = auto_pipeline.from_pipe(pipe, controlnet=None)
        assert pipe.__class__.__name__ == expected_class
        assert "controlnet" not in pipe.components

    def test_from_pipe_controlnet_new_task(self, controlnet):
        pipe_text2img = AutoPipelineForText2Image.from_pretrained("hf-internal-testing/tiny-stable-diffusion-torch")

        pipe_control_img2img = AutoPipelineForImage2Image.from_pipe(pipe_text2img, controlnet=controlnet)
        assert pipe_control_img2img.__class__.__name__ == "StableDiffusionControlNetImg2ImgPipeline"
        assert "controlnet" in pipe_control_img2img.components

        pipe_inpaint = AutoPipelineForInpainting.from_pipe(pipe_control_img2img, controlnet=None)
        assert pipe_inpaint.__class__.__name__ == "StableDiffusionInpaintPipeline"
        assert "controlnet" not in pipe_inpaint.components

        # testing `from_pipe` for text2img controlnet
        ## 1. from a different controlnet pipe, without controlnet argument
        pipe_control_text2img = AutoPipelineForText2Image.from_pipe(pipe_control_img2img)
        assert pipe_control_text2img.__class__.__name__ == "StableDiffusionControlNetPipeline"
        assert "controlnet" in pipe_control_text2img.components

        ## 2. from a different controlnet pipe, with controlnet argument
        pipe_control_text2img = AutoPipelineForText2Image.from_pipe(pipe_control_img2img, controlnet=controlnet)
        assert pipe_control_text2img.__class__.__name__ == "StableDiffusionControlNetPipeline"
        assert "controlnet" in pipe_control_text2img.components

        ## 3. from same controlnet pipeline class, with a different controlnet component
        pipe_control_text2img = AutoPipelineForText2Image.from_pipe(pipe_control_text2img, controlnet=controlnet)
        assert pipe_control_text2img.__class__.__name__ == "StableDiffusionControlNetPipeline"
        assert "controlnet" in pipe_control_text2img.components

        # testing from_pipe for inpainting
        ## 1. from a different controlnet pipeline class
        pipe_control_inpaint = AutoPipelineForInpainting.from_pipe(pipe_control_img2img)
        assert pipe_control_inpaint.__class__.__name__ == "StableDiffusionControlNetInpaintPipeline"
        assert "controlnet" in pipe_control_inpaint.components

        ## from a different controlnet pipe, with a different controlnet
        pipe_control_inpaint = AutoPipelineForInpainting.from_pipe(pipe_control_img2img, controlnet=controlnet)
        assert pipe_control_inpaint.__class__.__name__ == "StableDiffusionControlNetInpaintPipeline"
        assert "controlnet" in pipe_control_inpaint.components

        ## from same controlnet pipe, with a different controlnet
        pipe_control_inpaint = AutoPipelineForInpainting.from_pipe(pipe_control_inpaint, controlnet=controlnet)
        assert pipe_control_inpaint.__class__.__name__ == "StableDiffusionControlNetInpaintPipeline"
        assert "controlnet" in pipe_control_inpaint.components

        # testing from_pipe from img2img controlnet
        ## from a different controlnet pipe, without controlnet argument
        pipe_control_img2img = AutoPipelineForImage2Image.from_pipe(pipe_control_text2img)
        assert pipe_control_img2img.__class__.__name__ == "StableDiffusionControlNetImg2ImgPipeline"
        assert "controlnet" in pipe_control_img2img.components

        # from a different controlnet pipe, with a different controlnet component
        pipe_control_img2img = AutoPipelineForImage2Image.from_pipe(pipe_control_text2img, controlnet=controlnet)
        assert pipe_control_img2img.__class__.__name__ == "StableDiffusionControlNetImg2ImgPipeline"
        assert "controlnet" in pipe_control_img2img.components

        # from same controlnet pipeline class, with a different controlnet
        pipe_control_img2img = AutoPipelineForImage2Image.from_pipe(pipe_control_img2img, controlnet=controlnet)
        assert pipe_control_img2img.__class__.__name__ == "StableDiffusionControlNetImg2ImgPipeline"
        assert "controlnet" in pipe_control_img2img.components

    def test_from_pipe_optional_components(self, dummy_image_encoder):
        pipe = AutoPipelineForText2Image.from_pretrained(
            "hf-internal-testing/tiny-stable-diffusion-torch",
            image_encoder=dummy_image_encoder,
        )

        pipe = AutoPipelineForImage2Image.from_pipe(pipe)
        assert pipe.image_encoder is not None

        pipe = AutoPipelineForText2Image.from_pipe(pipe, image_encoder=None)
        assert pipe.image_encoder is None


@slow
class TestAutoPipelineIntegration:
    pipeline_mappings = {
        AutoPipelineForText2Image: AUTO_TEXT2IMAGE_PIPELINES_MAPPING,
        AutoPipelineForImage2Image: AUTO_IMAGE2IMAGE_PIPELINES_MAPPING,
        AutoPipelineForInpainting: AUTO_INPAINT_PIPELINES_MAPPING,
    }

    @pytest.mark.parametrize(
        "model_name, model_repo",
        [
            ("stable-diffusion", "stable-diffusion-v1-5/stable-diffusion-v1-5"),
            ("if", "DeepFloyd/IF-I-XL-v1.0"),
            ("kandinsky", "kandinsky-community/kandinsky-2-1"),
            ("kandinsky22", "kandinsky-community/kandinsky-2-2-decoder"),
        ],
    )
    def test_pipe_auto(self, model_name, model_repo):
        auto_pipes = [AutoPipelineForText2Image, AutoPipelineForImage2Image]
        if model_name not in ("kandinsky", "kandinsky22"):
            auto_pipes.append(AutoPipelineForInpainting)

        for pipe_from_class in auto_pipes:
            pipe_from = pipe_from_class.from_pretrained(model_repo, variant="fp16", dtype=torch.float16)
            assert isinstance(pipe_from, self.pipeline_mappings[pipe_from_class][model_name])
            pipe_from_config = dict(pipe_from.config)

            for pipe_to_class in auto_pipes:
                pipe_to = pipe_to_class.from_pipe(pipe_from)
                assert isinstance(pipe_to, self.pipeline_mappings[pipe_to_class][model_name])
                assert dict(pipe_to.config) == pipe_from_config

            del pipe_from, pipe_to
            gc.collect()

    def test_controlnet(self):
        model_repo = "stable-diffusion-v1-5/stable-diffusion-v1-5"
        controlnet = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-canny", torch_dtype=torch.float16)

        pipes = {}
        for auto_pipeline, mapping in self.pipeline_mappings.items():
            pipe = auto_pipeline.from_pretrained(model_repo, controlnet=controlnet, dtype=torch.float16)
            assert isinstance(pipe, mapping["stable-diffusion-controlnet"])
            pipes[auto_pipeline] = pipe

        for pipe_from in pipes.values():
            for auto_pipeline, mapping in self.pipeline_mappings.items():
                pipe_to = auto_pipeline.from_pipe(pipe_from)
                assert isinstance(pipe_to, mapping["stable-diffusion-controlnet"])
                assert dict(pipe_to.config) == dict(pipes[auto_pipeline].config)
