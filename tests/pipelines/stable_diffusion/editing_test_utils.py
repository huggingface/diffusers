import pytest
import torch
from PIL import Image
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel

from ...testing_utils import torch_device
from ..testing_utils import BasePipelineTesterConfig, PipelineTesterMixin


class EditingTesterConfig(BasePipelineTesterConfig):
    required_input_params_in_call_signature = frozenset(["image", "mask_image", "prompt"])
    optional_input_params = frozenset(["num_inference_steps", "output_type", "return_dict"])
    batch_input_params = frozenset()
    output_shape = (3, 16, 16)
    group_offloading_block_level_exclude_modules = ["vae"]

    def get_dummy_components(self):
        torch.manual_seed(0)
        vae = AutoencoderKL(
            in_channels=3,
            out_channels=3,
            latent_channels=4,
            block_out_channels=(8, 8),
            down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
            up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
            norm_num_groups=4,
        )
        torch.manual_seed(0)
        unet = UNet2DConditionModel(
            sample_size=8,
            in_channels=4,
            out_channels=4,
            layers_per_block=1,
            block_out_channels=(8,),
            down_block_types=("CrossAttnDownBlock2D",),
            up_block_types=("CrossAttnUpBlock2D",),
            norm_num_groups=4,
            cross_attention_dim=8,
            attention_head_dim=2,
        )
        torch.manual_seed(0)
        text_encoder = CLIPTextModel(
            CLIPTextConfig(
                vocab_size=8,
                hidden_size=8,
                intermediate_size=16,
                num_attention_heads=2,
                num_hidden_layers=1,
                max_position_embeddings=8,
                bos_token_id=0,
                eos_token_id=1,
                pad_token_id=1,
            )
        )
        vocab = {"<|startoftext|>": 0, "<|endoftext|>": 1, "r": 2, "e": 3, "d</w>": 4}
        tokenizer = CLIPTokenizer(vocab=vocab, merges=[], model_max_length=8)
        return {
            "vae": vae,
            "unet": unet,
            "tokenizer": tokenizer,
            "text_encoder": text_encoder,
            "scheduler": DDIMScheduler(),
            "safety_checker": None,
            "feature_extractor": None,
        }

    def get_dummy_inputs(self):
        mask = Image.new("L", (16, 16))
        mask.paste(255, (4, 4, 12, 12))
        image = Image.new("RGB", mask.size, "blue")
        image.paste("green", (4, 4, 12, 12))
        return {"image": image, "mask_image": mask, "prompt": "red", "num_inference_steps": 2, "output_type": "pt"}


class EditingTesterMixin(PipelineTesterMixin):
    @pytest.mark.skip(reason="Each call edits one image with an aligned binary mask.")
    def test_inference_batch_consistent(self):
        pass

    @pytest.mark.skip(reason="Attention branches represent one edit, not independent images.")
    def test_inference_batch_single_identical(self):
        pass

    def test_mask_and_processor_lifecycle(self):
        pipe = self.get_pipeline().to(torch_device)
        inputs = self.get_dummy_inputs()
        original = pipe.unet.attn_processors
        first = pipe(**inputs).images
        assert torch.isfinite(first).all()
        assert original == pipe.unet.attn_processors
        inputs["mask_image"].paste(0, (4, 4, 12, 12))
        with pytest.raises(ValueError, match="mask_image"):
            pipe(**inputs)
        inputs["mask_image"].paste(255, (0, 0, 8, 8))
        second = pipe(**inputs).images
        assert not torch.allclose(first, second)
        assert original == pipe.unet.attn_processors

    def test_restore_after_error(self):
        pipe = self.get_pipeline().to(torch_device)
        original = pipe.unet.attn_processors

        def fail_edit(module, args):
            if module.attn_processors != original:
                raise RuntimeError("Interrupted during denoising")

        hook = pipe.unet.register_forward_pre_hook(fail_edit)
        try:
            with pytest.raises(RuntimeError, match="Interrupted during denoising"):
                pipe(**self.get_dummy_inputs())
        finally:
            hook.remove()
        assert original == pipe.unet.attn_processors
