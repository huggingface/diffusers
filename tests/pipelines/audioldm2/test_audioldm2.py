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

import numpy as np
import pytest
import torch
from transformers import (
    ClapConfig,
    ClapFeatureExtractor,
    ClapModel,
    GPT2Config,
    GPT2LMHeadModel,
    RobertaTokenizer,
    SpeechT5HifiGan,
    SpeechT5HifiGanConfig,
    T5Config,
    T5EncoderModel,
    T5Tokenizer,
)

from diffusers import (
    AudioLDM2Pipeline,
    AudioLDM2ProjectionModel,
    AudioLDM2UNet2DConditionModel,
    AutoencoderKL,
    DDIMScheduler,
    LMSDiscreteScheduler,
    PNDMScheduler,
)
from diffusers.pipelines.audioldm2.pipeline_audioldm2 import prepare_inputs_for_generation
from diffusers.utils import is_transformers_version

from ...testing_utils import (
    assert_tensors_close,
    backend_empty_cache,
    enable_full_determinism,
    is_torch_version,
    nightly,
    torch_device,
)
from ..pipeline_params import TEXT_TO_AUDIO_BATCH_PARAMS, TEXT_TO_AUDIO_PARAMS
from ..testing_utils import BasePipelineTesterConfig, MemoryTesterMixin, PipelineTesterMixin


enable_full_determinism()


class AudioLDM2PipelineTesterConfig(BasePipelineTesterConfig):
    pipeline_class = AudioLDM2Pipeline
    required_input_params_in_call_signature = TEXT_TO_AUDIO_PARAMS
    batch_input_params = TEXT_TO_AUDIO_BATCH_PARAMS
    # AudioLDM2 generates audio, so it exposes `num_waveforms_per_prompt` instead of `num_images_per_prompt`.
    optional_input_params = frozenset(
        ["num_inference_steps", "num_waveforms_per_prompt", "generator", "latents", "output_type", "return_dict"]
    )
    # Waveform length for the default `audio_length_in_s`, with the tiny vocoder configured below.
    output_shape = (256,)

    def get_dummy_components(self):
        torch.manual_seed(0)
        unet = AudioLDM2UNet2DConditionModel(
            block_out_channels=(8, 16),
            layers_per_block=1,
            norm_num_groups=8,
            sample_size=32,
            in_channels=4,
            out_channels=4,
            down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
            up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
            cross_attention_dim=(8, 16),
        )
        scheduler = DDIMScheduler(
            beta_start=0.00085,
            beta_end=0.012,
            beta_schedule="scaled_linear",
            clip_sample=False,
            set_alpha_to_one=False,
        )
        torch.manual_seed(0)
        vae = AutoencoderKL(
            block_out_channels=[8, 16],
            in_channels=1,
            out_channels=1,
            norm_num_groups=8,
            down_block_types=["DownEncoderBlock2D", "DownEncoderBlock2D"],
            up_block_types=["UpDecoderBlock2D", "UpDecoderBlock2D"],
            latent_channels=4,
        )
        torch.manual_seed(0)
        text_branch_config = {
            "bos_token_id": 0,
            "eos_token_id": 2,
            "hidden_size": 8,
            "intermediate_size": 37,
            "layer_norm_eps": 1e-05,
            "num_attention_heads": 1,
            "num_hidden_layers": 1,
            "pad_token_id": 1,
            "vocab_size": 1000,
            "projection_dim": 8,
        }
        audio_branch_config = {
            "spec_size": 8,
            "window_size": 4,
            "num_mel_bins": 8,
            "intermediate_size": 37,
            "layer_norm_eps": 1e-05,
            "depths": [1, 1],
            "num_attention_heads": [1, 1],
            "num_hidden_layers": 1,
            "hidden_size": 192,
            "projection_dim": 8,
            "patch_size": 2,
            "patch_stride": 2,
            "patch_embed_input_channels": 4,
        }
        text_encoder_config = ClapConfig(
            text_config=text_branch_config, audio_config=audio_branch_config, projection_dim=16
        )
        text_encoder = ClapModel(text_encoder_config)
        tokenizer = RobertaTokenizer.from_pretrained("hf-internal-testing/tiny-random-roberta", model_max_length=77)
        feature_extractor = ClapFeatureExtractor.from_pretrained(
            "hf-internal-testing/tiny-random-ClapModel", hop_length=7900
        )

        torch.manual_seed(0)
        text_encoder_2_config = T5Config(
            vocab_size=32100,
            d_model=32,
            d_ff=37,
            d_kv=8,
            num_heads=1,
            num_layers=1,
        )
        text_encoder_2 = T5EncoderModel(text_encoder_2_config)
        tokenizer_2 = T5Tokenizer.from_pretrained("hf-internal-testing/tiny-random-T5Model", model_max_length=77)

        torch.manual_seed(0)
        language_model_config = GPT2Config(
            n_embd=16,
            n_head=1,
            n_layer=1,
            vocab_size=1000,
            n_ctx=99,
            n_positions=99,
        )
        language_model = GPT2LMHeadModel(language_model_config)
        language_model.config.max_new_tokens = 8

        torch.manual_seed(0)
        projection_model = AudioLDM2ProjectionModel(
            text_encoder_dim=16,
            text_encoder_1_dim=32,
            langauge_model_dim=16,
        )

        vocoder_config = SpeechT5HifiGanConfig(
            model_in_dim=8,
            sampling_rate=16000,
            upsample_initial_channel=16,
            upsample_rates=[2, 2],
            upsample_kernel_sizes=[4, 4],
            resblock_kernel_sizes=[3, 7],
            resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5]],
            normalize_before=False,
        )

        vocoder = SpeechT5HifiGan(vocoder_config)

        return {
            "unet": unet,
            "scheduler": scheduler,
            "vae": vae,
            "text_encoder": text_encoder,
            "text_encoder_2": text_encoder_2,
            "tokenizer": tokenizer,
            "tokenizer_2": tokenizer_2,
            "feature_extractor": feature_extractor,
            "language_model": language_model,
            "projection_model": projection_model,
            "vocoder": vocoder,
        }

    def get_dummy_inputs(self):
        return {
            "prompt": "A hammer hitting a wooden surface",
            "generator": self.get_generator(0),
            "num_inference_steps": 2,
            "guidance_scale": 6.0,
            # Request torch outputs so tests compare torch tensors directly (see `BasePipelineTesterConfig`).
            "output_type": "pt",
        }


class TestAudioLDM2Pipeline(AudioLDM2PipelineTesterConfig, PipelineTesterMixin):
    @pytest.mark.xfail(
        condition=is_transformers_version(">=", "4.54.1"),
        reason="Test currently fails on Transformers version 4.54.1.",
        strict=False,
    )
    def test_audioldm2_ddim(self):
        # Run on CPU: the expected slice below is CPU-specific.
        pipe = self.get_pipeline()

        audio = self.run_pipe(pipe)[0]

        assert audio.ndim == 1
        assert audio.shape == self.output_shape

        # fmt: off
        expected_slice = torch.tensor([2.602e-03, 1.729e-03, 1.863e-03, -2.219e-03, -2.656e-03, -2.017e-03, -2.648e-03, -2.115e-03, -2.502e-03, -2.081e-03])
        # fmt: on

        assert_tensors_close(audio[:10], expected_slice, atol=1e-4)

    def test_audioldm2_prompt_embeds(self):
        pipe = self.get_pipeline().to(torch_device)

        inputs = self.get_dummy_inputs()
        inputs["prompt"] = 3 * [inputs["prompt"]]

        # forward
        audio_1 = pipe(**inputs).audios[0]

        inputs = self.get_dummy_inputs()
        prompt = 3 * [inputs.pop("prompt")]

        text_inputs = pipe.tokenizer(
            prompt,
            padding="max_length",
            max_length=pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_inputs = text_inputs["input_ids"].to(torch_device)

        clap_prompt_embeds = pipe.text_encoder.get_text_features(text_inputs)
        if hasattr(clap_prompt_embeds, "pooler_output"):
            clap_prompt_embeds = clap_prompt_embeds.pooler_output
        clap_prompt_embeds = clap_prompt_embeds[:, None, :]

        text_inputs = pipe.tokenizer_2(
            prompt,
            padding="max_length",
            max_length=True,
            truncation=True,
            return_tensors="pt",
        )
        text_inputs = text_inputs["input_ids"].to(torch_device)

        t5_prompt_embeds = pipe.text_encoder_2(text_inputs)[0]

        projection_embeds = pipe.projection_model(clap_prompt_embeds, t5_prompt_embeds)[0]
        generated_prompt_embeds = pipe.generate_language_model(projection_embeds, max_new_tokens=8)

        inputs["prompt_embeds"] = t5_prompt_embeds
        inputs["generated_prompt_embeds"] = generated_prompt_embeds

        # forward
        audio_2 = pipe(**inputs).audios[0]

        assert_tensors_close(audio_1, audio_2, atol=1e-2, msg="Passing prompt embeds changed the output.")

    def test_audioldm2_negative_prompt_embeds(self):
        pipe = self.get_pipeline().to(torch_device)

        inputs = self.get_dummy_inputs()
        negative_prompt = 3 * ["this is a negative prompt"]
        inputs["negative_prompt"] = negative_prompt
        inputs["prompt"] = 3 * [inputs["prompt"]]

        # forward
        audio_1 = pipe(**inputs).audios[0]

        inputs = self.get_dummy_inputs()
        prompt = 3 * [inputs.pop("prompt")]

        embeds = []
        generated_embeds = []
        for p in [prompt, negative_prompt]:
            text_inputs = pipe.tokenizer(
                p,
                padding="max_length",
                max_length=pipe.tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            text_inputs = text_inputs["input_ids"].to(torch_device)

            clap_prompt_embeds = pipe.text_encoder.get_text_features(text_inputs)
            if hasattr(clap_prompt_embeds, "pooler_output"):
                clap_prompt_embeds = clap_prompt_embeds.pooler_output
            clap_prompt_embeds = clap_prompt_embeds[:, None, :]

            text_inputs = pipe.tokenizer_2(
                prompt,
                padding="max_length",
                max_length=True if len(embeds) == 0 else embeds[0].shape[1],
                truncation=True,
                return_tensors="pt",
            )
            text_inputs = text_inputs["input_ids"].to(torch_device)

            t5_prompt_embeds = pipe.text_encoder_2(text_inputs)[0]

            projection_embeds = pipe.projection_model(clap_prompt_embeds, t5_prompt_embeds)[0]
            generated_prompt_embeds = pipe.generate_language_model(projection_embeds, max_new_tokens=8)

            embeds.append(t5_prompt_embeds)
            generated_embeds.append(generated_prompt_embeds)

        inputs["prompt_embeds"], inputs["negative_prompt_embeds"] = embeds
        inputs["generated_prompt_embeds"], inputs["negative_generated_prompt_embeds"] = generated_embeds

        # forward
        audio_2 = pipe(**inputs).audios[0]

        assert_tensors_close(audio_1, audio_2, atol=1e-2, msg="Passing negative prompt embeds changed the output.")

    @pytest.mark.xfail(
        condition=is_transformers_version(">=", "4.54.1"),
        reason="Test currently fails on Transformers version 4.54.1.",
        strict=False,
    )
    def test_audioldm2_negative_prompt(self):
        # Run on CPU: the expected slice below is CPU-specific.
        components = self.get_dummy_components()
        components["scheduler"] = PNDMScheduler(skip_prk_steps=True)
        pipe = self.get_pipeline(**components)

        audio = self.run_pipe(pipe, negative_prompt="egg cracking")[0]

        assert audio.ndim == 1
        assert audio.shape == self.output_shape

        # fmt: off
        expected_slice = torch.tensor([0.0026, 0.0017, 0.0018, -0.0022, -0.0026, -0.002, -0.0026, -0.0021, -0.0025, -0.0021])
        # fmt: on

        assert_tensors_close(audio[:10], expected_slice, atol=1e-4)

    def test_audioldm2_num_waveforms_per_prompt(self):
        components = self.get_dummy_components()
        components["scheduler"] = PNDMScheduler(skip_prk_steps=True)
        pipe = self.get_pipeline(**components)

        prompt = "A hammer hitting a wooden surface"

        # test num_waveforms_per_prompt=1 (default)
        audios = pipe(prompt, num_inference_steps=2, output_type="pt").audios
        assert audios.shape == (1, *self.output_shape)

        # test num_waveforms_per_prompt=1 (default) for batch of prompts
        batch_size = 2
        audios = pipe([prompt] * batch_size, num_inference_steps=2, output_type="pt").audios
        assert audios.shape == (batch_size, *self.output_shape)

        # test num_waveforms_per_prompt for single prompt
        num_waveforms_per_prompt = 1
        audios = pipe(
            prompt, num_inference_steps=2, num_waveforms_per_prompt=num_waveforms_per_prompt, output_type="pt"
        ).audios
        assert audios.shape == (num_waveforms_per_prompt, *self.output_shape)

        # test num_waveforms_per_prompt for batch of prompts
        batch_size = 2
        audios = pipe(
            [prompt] * batch_size,
            num_inference_steps=2,
            num_waveforms_per_prompt=num_waveforms_per_prompt,
            output_type="pt",
        ).audios
        assert audios.shape == (batch_size * num_waveforms_per_prompt, *self.output_shape)

    def test_audioldm2_audio_length_in_s(self):
        pipe = self.get_pipeline().to(torch_device)
        vocoder_sampling_rate = pipe.vocoder.config.sampling_rate

        audio = self.run_pipe(pipe, audio_length_in_s=0.016)[0]
        assert audio.ndim == 1
        assert len(audio) / vocoder_sampling_rate == 0.016

        audio = self.run_pipe(pipe, audio_length_in_s=0.032)[0]
        assert audio.ndim == 1
        assert len(audio) / vocoder_sampling_rate == 0.032

    def test_audioldm2_vocoder_model_in_dim(self):
        pipe = self.get_pipeline().to(torch_device)

        prompt = ["hey"]

        audios = pipe(prompt, num_inference_steps=1, output_type="pt").audios
        assert audios.shape == (1, *self.output_shape)

        config = pipe.vocoder.config
        config.model_in_dim *= 2
        pipe.vocoder = SpeechT5HifiGan(config).to(torch_device)
        audios = pipe(prompt, num_inference_steps=1, output_type="pt").audios
        # waveform shape is unchanged, we just have 2x the number of mel channels in the spectrogram
        assert audios.shape == (1, *self.output_shape)

    def test_dict_tuple_outputs_equivalent(self, expected_slice=None, expected_max_difference=3e-4):
        # increase tolerance from 1e-4 -> 3e-4 to account for large composite model
        super().test_dict_tuple_outputs_equivalent(
            expected_slice=expected_slice, expected_max_difference=expected_max_difference
        )

    @pytest.mark.xfail(
        condition=is_torch_version(">=", "2.7"),
        reason="Test currently fails on PyTorch 2.7.",
        strict=False,
    )
    def test_inference_batch_single_identical(self, batch_size=3, expected_max_diff=2e-4):
        # increase tolerance from 1e-4 -> 2e-4 to account for large composite model
        super().test_inference_batch_single_identical(batch_size=batch_size, expected_max_diff=expected_max_diff)

    def test_save_load_local(self, tmp_path, base_pipe_output, expected_max_difference=2e-4):
        # increase tolerance from 1e-4 -> 2e-4 to account for large composite model
        super().test_save_load_local(tmp_path, base_pipe_output, expected_max_difference=expected_max_difference)

    def test_save_load_optional_components(self, tmp_path, expected_max_difference=2e-4):
        # increase tolerance from 1e-4 -> 2e-4 to account for large composite model
        super().test_save_load_optional_components(tmp_path, expected_max_difference=expected_max_difference)

    def test_to_dtype(self):
        components = self.get_dummy_components()
        pipe = self.get_pipeline(**components)

        # The method component.dtype returns the dtype of the first parameter registered in the model, not the
        # dtype of the entire model. In the case of CLAP, the first parameter is a float64 constant (logit scale)
        model_dtypes = {key: component.dtype for key, component in components.items() if hasattr(component, "dtype")}

        # Without the logit scale parameters, everything is float32
        model_dtypes.pop("text_encoder")
        assert all(dtype == torch.float32 for dtype in model_dtypes.values())

        # the CLAP sub-models are float32
        model_dtypes["clap_text_branch"] = components["text_encoder"].text_model.dtype
        assert all(dtype == torch.float32 for dtype in model_dtypes.values())

        # Once we send to fp16, all params are in half-precision, including the logit scale
        pipe.to(dtype=torch.float16)
        model_dtypes = {key: component.dtype for key, component in components.items() if hasattr(component, "dtype")}
        assert all(dtype == torch.float16 for dtype in model_dtypes.values())

    @pytest.mark.skip("Test not supported for now because of the use of `projection_model` in `encode_prompt()`.")
    def test_encode_prompt_works_in_isolation(self):
        pass

    def test_prepare_inputs_for_generation_position_ids(self):
        embeds = torch.zeros(3, 6, 8)
        attention_mask = torch.tensor([[1, 1, 0, 0, 0, 1], [1, 1, 1, 1, 0, 1], [1, 1, 1, 1, 1, 1]])

        model_inputs = prepare_inputs_for_generation(embeds, attention_mask=attention_mask, past_key_values=None)
        assert torch.equal(model_inputs["inputs_embeds"], embeds)
        assert torch.equal(
            model_inputs["position_ids"],
            torch.tensor([[0, 1, 1, 1, 1, 2], [0, 1, 2, 3, 1, 4], [0, 1, 2, 3, 4, 5]]),
        )

        extended_embeds = torch.zeros(3, 7, 8)
        extended_mask = torch.cat([attention_mask, torch.ones(3, 1, dtype=torch.long)], dim=1)
        cached_inputs = prepare_inputs_for_generation(
            extended_embeds, attention_mask=extended_mask, past_key_values=(torch.zeros(1),)
        )
        assert cached_inputs["inputs_embeds"].shape == (3, 1, 8)
        assert torch.equal(cached_inputs["position_ids"], torch.tensor([[3], [5], [6]]))

        no_mask_inputs = prepare_inputs_for_generation(embeds, attention_mask=None)
        assert no_mask_inputs["position_ids"] is None

        explicit_positions = torch.arange(6).unsqueeze(0).expand(3, -1)
        explicit_inputs = prepare_inputs_for_generation(
            embeds, attention_mask=attention_mask, position_ids=explicit_positions
        )
        assert torch.equal(explicit_inputs["position_ids"], explicit_positions)

    def test_generate_language_model_batched_matches_single(self):
        torch.manual_seed(0)
        config = GPT2Config(
            n_embd=32,
            n_layer=2,
            n_head=4,
            n_positions=64,
            vocab_size=10,
            bos_token_id=0,
            eos_token_id=0,
        )
        pipe = object.__new__(AudioLDM2Pipeline)
        pipe.__dict__["language_model"] = GPT2LMHeadModel(config).to(torch_device).eval()

        t5_lengths = [2, 4, 6]
        max_t5_len = max(t5_lengths)
        singles = []
        single_masks = []
        batched_rows = []
        batch_mask_rows = []

        for t5_len in t5_lengths:
            head = torch.randn(1, 4, 32, device=torch_device)
            t5 = torch.randn(1, t5_len, 32, device=torch_device)
            eos_1 = torch.randn(1, 1, 32, device=torch_device)
            pad_len = max_t5_len - t5_len

            singles.append(torch.cat([head, t5, eos_1], dim=1))
            single_masks.append(torch.ones(1, 4 + t5_len + 1, dtype=torch.long, device=torch_device))
            batched_rows.append(torch.cat([head, t5, torch.zeros(1, pad_len, 32, device=torch_device), eos_1], dim=1))
            batch_mask_rows.append([1] * (4 + t5_len) + [0] * pad_len + [1])

        batch = torch.cat(batched_rows, dim=0)
        batch_mask = torch.tensor(batch_mask_rows, dtype=torch.long, device=torch_device)

        with torch.no_grad():
            batched = pipe.generate_language_model(batch, attention_mask=batch_mask, max_new_tokens=8)
            refs = [
                pipe.generate_language_model(single, attention_mask=single_mask, max_new_tokens=8)
                for single, single_mask in zip(singles, single_masks)
            ]
            unmasked = pipe.generate_language_model(singles[0][:, :4], attention_mask=None, max_new_tokens=4)
            ones_masked = pipe.generate_language_model(
                singles[0][:, :4],
                attention_mask=torch.ones(1, 4, dtype=torch.long, device=torch_device),
                max_new_tokens=4,
            )

        for i, ref in enumerate(refs):
            assert_tensors_close(
                batched[i : i + 1],
                ref,
                atol=1e-5,
                msg=f"Batched prompt {i} with padding length {max_t5_len - t5_lengths[i]} diverged from single.",
            )
        assert_tensors_close(unmasked, ones_masked, atol=1e-5, msg="attention_mask=None diverged from all-ones mask.")

    def test_audioldm2_batched_prompts_different_padding_lengths(self):
        pipe = self.get_pipeline().to(torch_device)
        pipe.text_encoder.eval()
        pipe.text_encoder_2.eval()
        pipe.projection_model.eval()
        pipe.language_model.eval()

        prompts = [
            "cat",
            "A hammer hitting a wooden surface",
            "A loud thunderstorm with heavy rain falling on a tin roof in the middle of the night",
        ]
        token_lengths = (
            pipe.tokenizer_2(prompts, padding=True, truncation=True, return_tensors="pt")
            .attention_mask.sum(dim=1)
            .tolist()
        )
        assert len(set(token_lengths)) == len(prompts)

        with torch.no_grad():
            _, _, batched_gen = pipe.encode_prompt(
                prompt=prompts,
                device=torch_device,
                num_waveforms_per_prompt=1,
                do_classifier_free_guidance=True,
            )
            batched_neg, batched_pos = batched_gen.chunk(2)

            for i, prompt in enumerate(prompts):
                _, _, single_gen = pipe.encode_prompt(
                    prompt=prompt,
                    device=torch_device,
                    num_waveforms_per_prompt=1,
                    do_classifier_free_guidance=True,
                )
                single_neg, single_pos = single_gen.chunk(2)
                assert_tensors_close(
                    batched_pos[i : i + 1],
                    single_pos,
                    atol=1e-4,
                    msg=f"Batched prompt {i} generated embeddings diverged from single.",
                )
                assert_tensors_close(
                    batched_neg[i : i + 1],
                    single_neg,
                    atol=1e-4,
                    msg=f"Batched negative prompt {i} generated embeddings diverged from single.",
                )


class TestAudioLDM2PipelineMemory(AudioLDM2PipelineTesterConfig, MemoryTesterMixin):
    """Memory optimization tests (CPU offload, group offload, layerwise casting) for the AudioLDM2 pipeline."""

    @pytest.mark.skip("Test not supported.")
    def test_sequential_cpu_offload_forward_pass(self):
        pass

    # The pipeline encodes prompts through `text_encoder.get_text_features()` rather than the CLAP model's
    # `forward()`. Block-level offloading gates the ungrouped weights on that `forward`, so they stay on the offload
    # device; leaf level onloads each leaf on its own `forward` and is unaffected, so only block level is skipped.
    CLAP_BLOCK_OFFLOAD_SKIP = pytest.mark.skip(
        "`text_encoder.get_text_features()` bypasses the CLAP model's `forward()`, so block-level group offloading "
        "never onloads the embedding weights."
    )

    @CLAP_BLOCK_OFFLOAD_SKIP
    @MemoryTesterMixin._USE_STREAM
    def test_group_offloading_inference_block_level(self, base_pipe_output, use_stream, expected_max_difference=1e-4):
        pass

    @pytest.mark.skip("Not supported yet due to CLAPModel.")
    def test_sequential_offload_forward_pass_twice(self):
        pass

    @pytest.mark.skip("Not supported yet, the second forward has mixed devices and `vocoder` is not offloaded.")
    def test_cpu_offload_forward_pass_twice(self):
        pass

    @pytest.mark.skip("Not supported yet. `vocoder` is not offloaded.")
    def test_model_cpu_offload_forward_pass(self):
        pass


@nightly
class TestAudioLDM2PipelineIntegration:
    @pytest.fixture(autouse=True)
    def cleanup(self):
        gc.collect()
        backend_empty_cache(torch_device)
        yield
        gc.collect()
        backend_empty_cache(torch_device)

    def get_inputs(self, device, generator_device="cpu", dtype=torch.float32, seed=0):
        generator = torch.Generator(device=generator_device).manual_seed(seed)
        latents = np.random.RandomState(seed).standard_normal((1, 8, 128, 16))
        latents = torch.from_numpy(latents).to(device=device, dtype=dtype)
        inputs = {
            "prompt": "A hammer hitting a wooden surface",
            "latents": latents,
            "generator": generator,
            "num_inference_steps": 3,
            "guidance_scale": 2.5,
        }
        return inputs

    def get_inputs_tts(self, device, generator_device="cpu", dtype=torch.float32, seed=0):
        inputs = self.get_inputs(device, generator_device=generator_device, dtype=dtype, seed=seed)
        inputs["prompt"] = "A men saying"
        inputs["transcription"] = "hello my name is John"
        return inputs

    def test_audioldm2(self):
        model_id = "cvssp/audioldm2"
        language_model = GPT2LMHeadModel.from_pretrained(model_id, subfolder="language_model")
        audioldm_pipe = AudioLDM2Pipeline.from_pretrained(model_id, language_model=language_model)
        audioldm_pipe = audioldm_pipe.to(torch_device)
        audioldm_pipe.set_progress_bar_config(disable=None)

        inputs = self.get_inputs(torch_device)
        inputs["num_inference_steps"] = 25
        audio = audioldm_pipe(**inputs).audios[0]

        assert audio.ndim == 1
        assert len(audio) == 81952

        # check the portion of the generated audio with the largest dynamic range (reduces flakiness)
        audio_slice = audio[17275:17285]
        expected_slice = np.array([0.0791, 0.0666, 0.1158, 0.1227, 0.1171, -0.2880, -0.1940, -0.0283, -0.0126, 0.1127])
        max_diff = np.abs(expected_slice - audio_slice).max()
        assert max_diff < 1e-3

    def test_audioldm2_lms(self):
        model_id = "cvssp/audioldm2"
        language_model = GPT2LMHeadModel.from_pretrained(model_id, subfolder="language_model")
        audioldm_pipe = AudioLDM2Pipeline.from_pretrained(model_id, language_model=language_model)
        audioldm_pipe.scheduler = LMSDiscreteScheduler.from_config(audioldm_pipe.scheduler.config)
        audioldm_pipe = audioldm_pipe.to(torch_device)
        audioldm_pipe.set_progress_bar_config(disable=None)

        inputs = self.get_inputs(torch_device)
        audio = audioldm_pipe(**inputs).audios[0]

        assert audio.ndim == 1
        assert len(audio) == 81952

        # check the portion of the generated audio with the largest dynamic range (reduces flakiness)
        audio_slice = audio[31390:31400]
        expected_slice = np.array(
            [-0.1318, -0.0577, 0.0446, -0.0573, 0.0659, 0.1074, -0.2600, 0.0080, -0.2190, -0.4301]
        )
        max_diff = np.abs(expected_slice - audio_slice).max()
        assert max_diff < 1e-3

    def test_audioldm2_large(self):
        model_id = "cvssp/audioldm2-large"
        language_model = GPT2LMHeadModel.from_pretrained(model_id, subfolder="language_model")
        audioldm_pipe = AudioLDM2Pipeline.from_pretrained(model_id, language_model=language_model)
        audioldm_pipe = audioldm_pipe.to(torch_device)
        audioldm_pipe.set_progress_bar_config(disable=None)

        inputs = self.get_inputs(torch_device)
        audio = audioldm_pipe(**inputs).audios[0]

        assert audio.ndim == 1
        assert len(audio) == 81952

        # check the portion of the generated audio with the largest dynamic range (reduces flakiness)
        audio_slice = audio[8825:8835]
        expected_slice = np.array(
            [-0.1829, -0.1461, 0.0759, -0.1493, -0.1396, 0.5783, 0.3001, -0.3038, -0.0639, -0.2244]
        )
        max_diff = np.abs(expected_slice - audio_slice).max()
        assert max_diff < 1e-3

    def test_audioldm2_tts(self):
        model_id = "anhnct/audioldm2_gigaspeech"
        language_model = GPT2LMHeadModel.from_pretrained(model_id, subfolder="language_model")
        audioldm_tts_pipe = AudioLDM2Pipeline.from_pretrained(model_id, language_model=language_model)
        audioldm_tts_pipe = audioldm_tts_pipe.to(torch_device)
        audioldm_tts_pipe.set_progress_bar_config(disable=None)

        inputs = self.get_inputs_tts(torch_device)
        audio = audioldm_tts_pipe(**inputs).audios[0]

        assert audio.ndim == 1
        assert len(audio) == 81952

        # check the portion of the generated audio with the largest dynamic range (reduces flakiness)
        audio_slice = audio[8825:8835]
        expected_slice = np.array(
            [-0.0021, -0.0009, -0.0029, -0.0005, -0.0013, -0.0015, -0.0012, -0.0024, -0.0013, -0.0040]
        )
        max_diff = np.abs(expected_slice - audio_slice).max()
        assert max_diff < 1e-3
