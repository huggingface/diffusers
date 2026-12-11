import pytest
import torch

from diffusers import (
    AuraFlowPipeline,
    Kandinsky3Img2ImgPipeline,
    Kandinsky3Pipeline,
    Lumina2Pipeline,
    PRXPipeline,
    PRXPixelPipeline,
    SanaControlNetPipeline,
    SanaPAGPipeline,
    SanaPipeline,
    SanaSprintImg2ImgPipeline,
    SanaSprintPipeline,
)


@pytest.mark.parametrize(("num_images_per_prompt", "rows"), [(1, [0, 1]), (2, [0, 0, 1, 1])])
class TestPromptAttentionMask:
    @pytest.fixture
    def pipe(self, pipeline_class):
        pipe = pipeline_class.__new__(pipeline_class)
        pipe.text_encoder = None
        pipe.transformer = None
        return pipe

    @pytest.fixture
    def prompt_inputs(self):
        embeds = torch.arange(6, dtype=torch.float32).reshape(2, 3, 1)
        masks = torch.tensor([[True, True, False], [True, False, False]])
        return embeds, masks

    @pytest.mark.parametrize(
        "pipeline_class",
        [
            SanaPipeline,
            SanaControlNetPipeline,
            SanaPAGPipeline,
            AuraFlowPipeline,
            PRXPipeline,
            PRXPixelPipeline,
        ],
    )
    def test_positive_and_negative_masks_follow_embeddings(self, pipe, prompt_inputs, num_images_per_prompt, rows):
        embeds, masks = prompt_inputs
        negative_embeds, negative_masks = -1 - embeds, masks.flip([0])
        positive, positive_mask, negative, negative_mask = pipe.encode_prompt(
            None,
            device=torch.device("cpu"),
            num_images_per_prompt=num_images_per_prompt,
            do_classifier_free_guidance=True,
            prompt_embeds=embeds,
            prompt_attention_mask=masks,
            negative_prompt_embeds=negative_embeds,
            negative_prompt_attention_mask=negative_masks,
        )

        torch.testing.assert_close((positive, negative), (embeds[rows], negative_embeds[rows]))
        torch.testing.assert_close(
            torch.stack((positive_mask, negative_mask)), torch.stack((masks[rows], negative_masks[rows]))
        )

    @pytest.mark.parametrize(
        ("pipeline_class", "kwargs"),
        [
            (SanaSprintPipeline, {}),
            (SanaSprintImg2ImgPipeline, {}),
            (Lumina2Pipeline, {"do_classifier_free_guidance": False, "system_prompt": ""}),
        ],
    )
    def test_positive_mask_follows_embeddings(self, pipe, kwargs, prompt_inputs, num_images_per_prompt, rows):
        embeds, masks = prompt_inputs
        positive, positive_mask, *_ = pipe.encode_prompt(
            None,
            device=torch.device("cpu"),
            num_images_per_prompt=num_images_per_prompt,
            prompt_embeds=embeds,
            prompt_attention_mask=masks,
            **kwargs,
        )

        torch.testing.assert_close(positive, embeds[rows])
        torch.testing.assert_close(positive_mask, masks[rows])

    @pytest.mark.parametrize("pipeline_class", [Kandinsky3Pipeline, Kandinsky3Img2ImgPipeline])
    def test_kandinsky_masks_follow_embeddings(self, pipe, prompt_inputs, num_images_per_prompt, rows):
        embeds, masks = prompt_inputs
        negative_embeds, negative_masks = -1 - embeds, masks.flip([0])
        positive, negative, positive_mask, negative_mask = pipe.encode_prompt(
            None,
            device=torch.device("cpu"),
            num_images_per_prompt=num_images_per_prompt,
            do_classifier_free_guidance=True,
            prompt_embeds=embeds,
            attention_mask=masks,
            negative_prompt_embeds=negative_embeds,
            negative_attention_mask=negative_masks,
        )

        torch.testing.assert_close((positive, negative), (embeds[rows], negative_embeds[rows]))
        torch.testing.assert_close(
            torch.stack((positive_mask, negative_mask)), torch.stack((masks[rows], negative_masks[rows]))
        )
