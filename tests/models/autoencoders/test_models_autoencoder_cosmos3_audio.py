# coding=utf-8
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

import pytest
import torch

from diffusers.models.autoencoders.autoencoder_cosmos3_audio import (
    Cosmos3AVAEAudioTokenizer,
    Snake1d,
)
from diffusers.models.autoencoders.autoencoder_oobleck import OobleckDiagonalGaussianDistribution
from diffusers.utils.torch_utils import randn_tensor

from ...testing_utils import torch_device
from ..testing_utils import BaseModelTesterConfig, ModelTesterMixin, TrainingTesterMixin


class Cosmos3AVAEAudioTokenizerTesterConfig(BaseModelTesterConfig):
    @property
    def main_input_name(self):
        return "sample"

    @property
    def model_class(self):
        return Cosmos3AVAEAudioTokenizer

    @property
    def output_shape(self):
        return (2, 16)

    @property
    def generator(self):
        return torch.Generator("cpu").manual_seed(0)

    def get_init_dict(self):
        return {
            "sampling_rate": 16,
            "hop_size": 4,
            "input_channels": 1,
            "stereo": True,
            "normalize_volume": True,
            "enc_dim": 4,
            "enc_num_blocks": 1,
            "enc_n_fft": 8,
            "enc_hop_length": 2,
            "enc_latent_dim": 8,
            "enc_c_mults": (1,),
            "enc_strides": (2,),
            "vocoder_input_dim": 4,
            "dec_dim": 4,
            "dec_c_mults": (1, 2),
            "dec_strides": (2, 2),
            "dec_out_channels": 2,
        }

    def get_dummy_inputs(self):
        audio = randn_tensor((2, 2, 16), generator=self.generator, device=torch_device)
        return {"sample": audio}


class TestCosmos3AVAEAudioTokenizer(Cosmos3AVAEAudioTokenizerTesterConfig, ModelTesterMixin):
    base_precision = 1e-2


class TestCosmos3AVAEAudioTokenizerTraining(Cosmos3AVAEAudioTokenizerTesterConfig, TrainingTesterMixin):
    """Training tests for Cosmos3AVAEAudioTokenizer."""


def test_cosmos3_audio_tokenizer_encode_decode_forward_shapes():
    torch.manual_seed(0)
    model = Cosmos3AVAEAudioTokenizer(**Cosmos3AVAEAudioTokenizerTesterConfig().get_init_dict()).eval()
    state_dict = model.state_dict()
    assert "encoder.layers.1.norm.weight" in state_dict
    assert "encoder.layers.1.norm.bias" not in state_dict
    assert "encoder.layers.1.dwconv.1.weight" in state_dict
    assert "encoder.layers.1.pwconv1.weight" in state_dict
    assert "encoder.layers.1.pwconv2.weight" in state_dict

    audio = torch.randn(2, 2, 15)

    encoded = model.encode(audio)
    assert isinstance(encoded.latent_dist, OobleckDiagonalGaussianDistribution)
    assert encoded.latent_dist.mean.shape == (2, 4, 4)
    assert encoded.latent_dist.scale.shape == (2, 4, 4)

    latents = encoded.latent_dist.mode()
    decoded = model.decode(latents)
    assert decoded.shape == (2, 2, 16)
    assert decoded.min() >= -1.0
    assert decoded.max() <= 1.0

    forward_output = model(audio)
    assert forward_output.sample.shape == (2, 2, 16)

    tuple_output = model(audio, return_dict=False)
    assert tuple_output[0].shape == (2, 2, 16)


def test_cosmos3_audio_tokenizer_normalizes_each_clip_independently():
    torch.manual_seed(0)
    model = Cosmos3AVAEAudioTokenizer(**Cosmos3AVAEAudioTokenizerTesterConfig().get_init_dict()).eval()
    loud_clip = torch.linspace(-1.0, 1.0, 32).reshape(1, 2, 16)
    quiet_clip = loud_clip * 0.01

    with torch.no_grad():
        alone = model.encode(quiet_clip).latent_dist
        batched = model.encode(torch.cat([quiet_clip, loud_clip])).latent_dist

    torch.testing.assert_close(batched.mean[:1], alone.mean)
    torch.testing.assert_close(batched.scale[:1], alone.scale)


def test_cosmos3_audio_tokenizer_encode_tuple_and_seeded_sample():
    torch.manual_seed(0)
    model = Cosmos3AVAEAudioTokenizer(**Cosmos3AVAEAudioTokenizerTesterConfig().get_init_dict()).eval()
    audio = torch.randn(1, 2, 16)

    posterior = model.encode(audio, return_dict=False)[0]
    sample_a = posterior.sample(generator=torch.Generator("cpu").manual_seed(13))
    sample_b = posterior.sample(generator=torch.Generator("cpu").manual_seed(13))

    assert torch.allclose(sample_a, sample_b)
    assert sample_a.shape == (1, 4, 4)
    assert posterior.kl().ndim == 0


def test_cosmos3_audio_encoder_reuses_snake1d():
    model = Cosmos3AVAEAudioTokenizer(**Cosmos3AVAEAudioTokenizerTesterConfig().get_init_dict())
    act = model.encoder.layers[1].act

    assert isinstance(act, Snake1d)
    assert act.state_dict()["alpha"].shape == (1, 16, 1)


def test_cosmos3_audio_tokenizer_decoder_only_state_disables_encode():
    model = Cosmos3AVAEAudioTokenizer(**Cosmos3AVAEAudioTokenizerTesterConfig().get_init_dict())
    decoder_only_state_dict = {key: value for key, value in model.state_dict().items() if key.startswith("decoder.")}

    decoder_only_model = Cosmos3AVAEAudioTokenizer(**Cosmos3AVAEAudioTokenizerTesterConfig().get_init_dict())
    decoder_only_model._fix_state_dict_keys_on_load(decoder_only_state_dict)
    decoder_only_model.load_state_dict(decoder_only_state_dict, strict=True)

    assert decoder_only_model.encoder is None
    with pytest.raises(ValueError, match="decoder-only weights"):
        decoder_only_model.encode(torch.randn(1, 2, 16))
