from types import SimpleNamespace

import pytest
import torch

from diffusers import (
    AuraFlowPipeline,
    EasyAnimateControlPipeline,
    EasyAnimateInpaintPipeline,
    EasyAnimatePipeline,
    HunyuanDiTControlNetPipeline,
    HunyuanDiTPAGPipeline,
    HunyuanDiTPipeline,
    Kandinsky3Img2ImgPipeline,
    Kandinsky3Pipeline,
    LTX2ConditionPipeline,
    LTX2DFRPipeline,
    LTX2DFRTemporalRefinePipeline,
    LTX2HDRPipeline,
    LTX2ImageToVideoPipeline,
    LTX2InContextPipeline,
    LTX2Pipeline,
    LTXConditionPipeline,
    LTXI2VLongMultiPromptPipeline,
    LTXImageToVideoPipeline,
    LTXPipeline,
    Lumina2Pipeline,
    LuminaPipeline,
    PRXPipeline,
    PRXPixelPipeline,
    SanaControlNetPipeline,
    SanaImageToVideoPipeline,
    SanaPAGPipeline,
    SanaPipeline,
    SanaSprintImg2ImgPipeline,
    SanaSprintPipeline,
    SanaVideoPipeline,
)


class _DummyBatchEncoding(SimpleNamespace):
    def to(self, device):
        return _DummyBatchEncoding(
            input_ids=self.input_ids.to(device),
            attention_mask=self.attention_mask.to(device),
        )


class _DummyTextEncoderOutput:
    def __init__(self, last_hidden_state):
        self.last_hidden_state = last_hidden_state
        self.hidden_states = (last_hidden_state, last_hidden_state)

    def __getitem__(self, index):
        return (self.last_hidden_state,)[index]


class _DummyTextEncoder(torch.nn.Module):
    dtype = torch.float32
    device = torch.device("cpu")

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False):
        return _DummyTextEncoderOutput(input_ids.unsqueeze(-1).to(dtype=self.dtype))


class _DummyTokenizer:
    pad_token = "<pad>"
    eos_token = "</s>"
    padding_side = "right"
    model_max_length = 8

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return messages[0]["content"][0]["text"]

    def __call__(
        self,
        text,
        padding=True,
        max_length=None,
        pad_to_multiple_of=None,
        padding_side=None,
        **kwargs,
    ):
        prompts = [text] if isinstance(text, str) else list(text)
        tokenized = [[sum(ord(ch) for ch in tok) for tok in prompt.split()] for prompt in prompts]
        longest = max((len(ids) for ids in tokenized), default=1)
        if padding == "max_length" and max_length is not None:
            seq_len = max_length
        else:
            seq_len = longest
            if pad_to_multiple_of:
                seq_len = ((seq_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
        side = padding_side or self.padding_side
        input_ids = []
        attention_mask = []
        for ids in tokenized:
            ids = ids[:seq_len]
            pad_len = seq_len - len(ids)
            if side == "left":
                input_ids.append([0] * pad_len + ids)
                attention_mask.append([0] * pad_len + [1] * len(ids))
            else:
                input_ids.append(ids + [0] * pad_len)
                attention_mask.append([1] * len(ids) + [0] * pad_len)
        return _DummyBatchEncoding(
            input_ids=torch.tensor(input_ids, dtype=torch.long),
            attention_mask=torch.tensor(attention_mask, dtype=torch.long),
        )


def _assert_encoded_masks_follow_embeddings(tokenizer, prompts, embeds, mask, rows):
    expected = tokenizer(prompts, padding="max_length", max_length=embeds.shape[1])
    torch.testing.assert_close(embeds[..., 0], expected.input_ids[rows].to(dtype=embeds.dtype))
    torch.testing.assert_close(mask.bool(), expected.attention_mask.bool()[rows])
    torch.testing.assert_close(mask.bool(), embeds[..., 0] != 0)


@pytest.mark.parametrize(("num_images_per_prompt", "rows"), [(1, [0, 1]), (2, [0, 0, 1, 1])])
class TestPromptAttentionMask:
    @pytest.fixture
    def pipe(self, pipeline_class):
        pipe = pipeline_class.__new__(pipeline_class)
        pipe.text_encoder = None
        pipe.transformer = None
        return pipe

    @pytest.fixture
    def encoded_pipe(self, pipeline_class):
        pipe = pipeline_class.__new__(pipeline_class)
        pipe.tokenizer = _DummyTokenizer()
        pipe.tokenizer_2 = None
        pipe.text_encoder = _DummyTextEncoder()
        pipe.text_encoder_2 = None
        pipe.transformer = None
        pipe.max_sequence_length = 8
        pipe.enable_text_attention_mask = True
        return pipe

    @pytest.fixture
    def prompt_inputs(self):
        embeds = torch.arange(6, dtype=torch.float32).reshape(2, 3, 1)
        masks = torch.tensor([[True, True, False], [True, False, False]])
        return embeds, masks

    @pytest.fixture
    def text_prompts(self):
        return ["alpha beta", "gamma"], ["delta", "epsilon zeta"]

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

    @pytest.mark.parametrize("pipeline_class", [SanaVideoPipeline, SanaImageToVideoPipeline])
    def test_sana_video_masks_follow_embeddings(self, pipe, prompt_inputs, num_images_per_prompt, rows):
        embeds, masks = prompt_inputs
        negative_embeds, negative_masks = -1 - embeds, masks.flip([0])
        positive, positive_mask, negative, negative_mask = pipe.encode_prompt(
            None,
            device=torch.device("cpu"),
            num_videos_per_prompt=num_images_per_prompt,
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

    @pytest.mark.parametrize(
        "pipeline_class",
        [
            LTXPipeline,
            LTXImageToVideoPipeline,
            LTXConditionPipeline,
            LTXI2VLongMultiPromptPipeline,
            LTX2Pipeline,
            LTX2ImageToVideoPipeline,
            LTX2ConditionPipeline,
            LTX2HDRPipeline,
            LTX2InContextPipeline,
        ],
    )
    def test_ltx_masks_follow_embeddings(self, encoded_pipe, text_prompts, num_images_per_prompt, rows):
        prompts, negative_prompts = text_prompts
        positive, positive_mask, negative, negative_mask = encoded_pipe.encode_prompt(
            prompts,
            negative_prompt=negative_prompts,
            do_classifier_free_guidance=True,
            num_videos_per_prompt=num_images_per_prompt,
            max_sequence_length=4,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

        _assert_encoded_masks_follow_embeddings(encoded_pipe.tokenizer, prompts, positive, positive_mask, rows)
        _assert_encoded_masks_follow_embeddings(
            encoded_pipe.tokenizer, negative_prompts, negative, negative_mask, rows
        )

    @pytest.mark.parametrize("pipeline_class", [LTX2DFRPipeline, LTX2DFRTemporalRefinePipeline])
    def test_ltx2_dfr_masks_follow_embeddings(self, encoded_pipe, text_prompts, num_images_per_prompt, rows):
        prompts, _ = text_prompts
        positive, positive_mask = encoded_pipe.encode_prompt(
            prompts,
            num_videos_per_prompt=num_images_per_prompt,
            max_sequence_length=4,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

        _assert_encoded_masks_follow_embeddings(encoded_pipe.tokenizer, prompts, positive, positive_mask, rows)

    @pytest.mark.parametrize(
        "pipeline_class",
        [
            HunyuanDiTPipeline,
            HunyuanDiTPAGPipeline,
            HunyuanDiTControlNetPipeline,
            EasyAnimatePipeline,
            EasyAnimateControlPipeline,
            EasyAnimateInpaintPipeline,
        ],
    )
    def test_hunyuandit_and_easyanimate_masks_follow_embeddings(
        self, encoded_pipe, text_prompts, num_images_per_prompt, rows
    ):
        prompts, negative_prompts = text_prompts
        positive, negative, positive_mask, negative_mask = encoded_pipe.encode_prompt(
            prompts,
            num_images_per_prompt=num_images_per_prompt,
            do_classifier_free_guidance=True,
            negative_prompt=negative_prompts,
            device=torch.device("cpu"),
            dtype=torch.float32,
            max_sequence_length=4,
        )

        _assert_encoded_masks_follow_embeddings(encoded_pipe.tokenizer, prompts, positive, positive_mask, rows)
        _assert_encoded_masks_follow_embeddings(
            encoded_pipe.tokenizer, negative_prompts, negative, negative_mask, rows
        )

    @pytest.mark.parametrize("pipeline_class", [LuminaPipeline])
    def test_lumina_masks_follow_embeddings(self, encoded_pipe, text_prompts, num_images_per_prompt, rows):
        prompts, negative_prompts = text_prompts
        positive, positive_mask, negative, negative_mask = encoded_pipe.encode_prompt(
            prompts,
            do_classifier_free_guidance=True,
            negative_prompt=negative_prompts,
            num_images_per_prompt=num_images_per_prompt,
            device=torch.device("cpu"),
        )

        _assert_encoded_masks_follow_embeddings(encoded_pipe.tokenizer, prompts, positive, positive_mask, rows)
        _assert_encoded_masks_follow_embeddings(
            encoded_pipe.tokenizer, negative_prompts, negative, negative_mask, rows
        )
