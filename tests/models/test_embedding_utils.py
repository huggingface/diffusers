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

import numpy as np
import pytest
import torch

from diffusers.models.embeddings import (
    apply_rotary_emb,
    apply_rotary_emb_allegro,
    get_1d_rotary_pos_embed,
    get_1d_sincos_pos_embed_from_grid,
    get_2d_rotary_pos_embed,
    get_2d_rotary_pos_embed_from_grid,
    get_2d_rotary_pos_embed_lumina,
    get_2d_sincos_pos_embed,
    get_2d_sincos_pos_embed_from_grid,
    get_3d_rotary_pos_embed,
    get_3d_rotary_pos_embed_allegro,
    get_3d_sincos_pos_embed,
    get_fourier_embeds_from_boundingbox,
    get_timestep_embedding,
)

from ..testing_utils import assert_tensors_close


def randn(*shape):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(0))


class TestTimestepEmbedding:
    def test_timestep_embeddings(self):
        embedding_dim = 256
        timesteps = torch.arange(16)

        t1 = get_timestep_embedding(timesteps, embedding_dim)

        # first vector should always be composed only of 0's and 1's
        assert (t1[0, : embedding_dim // 2] - 0).abs().sum() < 1e-5
        assert (t1[0, embedding_dim // 2 :] - 1).abs().sum() < 1e-5

        # last element of each vector should be one
        assert (t1[:, -1] - 1).abs().sum() < 1e-5

        # For large embeddings (e.g. 128) the frequency of every vector is higher
        # than the previous one which means that the gradients of later vectors are
        # ALWAYS higher than the previous ones
        grad_mean = np.abs(np.gradient(t1, axis=-1)).mean(axis=1)

        prev_grad = 0.0
        for grad in grad_mean:
            assert grad > prev_grad
            prev_grad = grad

    def test_timestep_flip_sin_cos(self):
        embedding_dim = 16
        timesteps = torch.arange(10)

        t1 = get_timestep_embedding(timesteps, embedding_dim, flip_sin_to_cos=True)
        t1 = torch.cat([t1[:, embedding_dim // 2 :], t1[:, : embedding_dim // 2]], dim=-1)

        t2 = get_timestep_embedding(timesteps, embedding_dim, flip_sin_to_cos=False)

        assert_tensors_close(t1, t2, atol=1e-3, rtol=1e-3)

    def test_timestep_downscale_freq_shift(self):
        embedding_dim = 16
        timesteps = torch.arange(10)

        t1 = get_timestep_embedding(timesteps, embedding_dim, downscale_freq_shift=0)
        t2 = get_timestep_embedding(timesteps, embedding_dim, downscale_freq_shift=1)

        # get cosine half (vectors that are wrapped into cosine)
        cosine_half = (t1 - t2)[:, embedding_dim // 2 :]

        # cosine needs to be negative
        assert (np.abs((cosine_half <= 0).numpy()) - 1).sum() < 1e-5

    def test_timestep_odd_embedding_dim(self):
        timesteps = torch.arange(10)

        t1 = get_timestep_embedding(timesteps, 17)
        t2 = get_timestep_embedding(timesteps, 16)

        assert t1.shape == (10, 17)
        assert (t1[:, -1] == 0).all()
        assert_tensors_close(t1[:, :-1], t2)

    def test_sinoid_embeddings_hardcoded(self):
        embedding_dim = 64
        timesteps = torch.arange(128)

        # standard unet, score_vde
        t1 = get_timestep_embedding(timesteps, embedding_dim, downscale_freq_shift=1, flip_sin_to_cos=False)
        # glide, ldm
        t2 = get_timestep_embedding(timesteps, embedding_dim, downscale_freq_shift=0, flip_sin_to_cos=True)
        # grad-tts
        t3 = get_timestep_embedding(timesteps, embedding_dim, scale=1000)

        assert_tensors_close(
            t1[23:26, 47:50].flatten(),
            torch.tensor([0.9646, 0.9804, 0.9892, 0.9615, 0.9787, 0.9882, 0.9582, 0.9769, 0.9872]),
            atol=1e-3,
            rtol=1e-3,
        )
        assert_tensors_close(
            t2[23:26, 47:50].flatten(),
            torch.tensor([0.3019, 0.2280, 0.1716, 0.3146, 0.2377, 0.1790, 0.3272, 0.2474, 0.1864]),
            atol=1e-3,
            rtol=1e-3,
        )
        assert_tensors_close(
            t3[23:26, 47:50].flatten(),
            torch.tensor([-0.9801, -0.9464, -0.9349, -0.3952, 0.8887, -0.9709, 0.5299, -0.2853, -0.9927]),
            atol=1e-3,
            rtol=1e-3,
        )


class TestSinCosPosEmbed:
    def test_1d_from_grid(self):
        embed_dim = 8
        pos = torch.arange(6, dtype=torch.float32)

        emb = get_1d_sincos_pos_embed_from_grid(embed_dim, pos)

        assert emb.shape == (6, embed_dim)
        assert emb.dtype == torch.float64
        # position 0 is all 0's in the sine half and all 1's in the cosine half
        assert (emb[0, : embed_dim // 2] == 0).all()
        assert (emb[0, embed_dim // 2 :] == 1).all()
        # the first frequency is 1
        assert_tensors_close(emb[:, 0], pos.double().sin())
        assert_tensors_close(emb[:, embed_dim // 2], pos.double().cos())

    def test_1d_from_grid_flip_sin_to_cos(self):
        embed_dim = 8
        pos = torch.arange(6, dtype=torch.float32)

        emb = get_1d_sincos_pos_embed_from_grid(embed_dim, pos)
        flipped = get_1d_sincos_pos_embed_from_grid(embed_dim, pos, flip_sin_to_cos=True)

        assert_tensors_close(flipped, torch.cat([emb[:, embed_dim // 2 :], emb[:, : embed_dim // 2]], dim=1))

    def test_1d_from_grid_dtype(self):
        pos = torch.arange(6, dtype=torch.float32)

        emb = get_1d_sincos_pos_embed_from_grid(8, pos, dtype=torch.float32)

        assert emb.dtype == torch.float32
        assert_tensors_close(emb, get_1d_sincos_pos_embed_from_grid(8, pos).float())

    def test_2d_from_grid(self):
        embed_dim = 8
        grid = randn(2, 3, 5)

        emb = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)

        assert emb.shape == (15, embed_dim)
        assert_tensors_close(emb[:, : embed_dim // 2], get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0]))
        assert_tensors_close(emb[:, embed_dim // 2 :], get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1]))

    @pytest.mark.parametrize("fn", [get_1d_sincos_pos_embed_from_grid, get_2d_sincos_pos_embed_from_grid])
    def test_from_grid_odd_embed_dim_raises(self, fn):
        with pytest.raises(ValueError, match="divisible by 2"):
            fn(7, randn(2, 3, 5))

    def test_2d(self):
        embed_dim, grid_size = 8, 4

        emb = get_2d_sincos_pos_embed(embed_dim, grid_size, base_size=grid_size)

        assert emb.shape == (grid_size * grid_size, embed_dim)
        # tokens are in row-major order: the first half encodes the column, the second half encodes the row
        rows = torch.arange(grid_size, dtype=torch.float32).repeat_interleave(grid_size)
        cols = torch.arange(grid_size, dtype=torch.float32).repeat(grid_size)
        assert_tensors_close(emb[:, : embed_dim // 2], get_1d_sincos_pos_embed_from_grid(embed_dim // 2, cols))
        assert_tensors_close(emb[:, embed_dim // 2 :], get_1d_sincos_pos_embed_from_grid(embed_dim // 2, rows))

    def test_2d_tuple_grid_size(self):
        emb = get_2d_sincos_pos_embed(8, (2, 3))

        assert emb.shape == (6, 8)

    def test_2d_interpolation_scale(self):
        # positions are `arange(grid_size) / (grid_size / base_size) / interpolation_scale`
        emb_scaled = get_2d_sincos_pos_embed(8, 4, base_size=4, interpolation_scale=2.0)
        emb_base = get_2d_sincos_pos_embed(8, 4, base_size=2)

        assert_tensors_close(emb_scaled, emb_base)

    def test_2d_extra_tokens(self):
        embed_dim, grid_size, extra_tokens = 8, 4, 2

        emb = get_2d_sincos_pos_embed(embed_dim, grid_size)
        emb_extra = get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=True, extra_tokens=extra_tokens)

        assert emb_extra.shape == (extra_tokens + grid_size * grid_size, embed_dim)
        assert (emb_extra[:extra_tokens] == 0).all()
        assert_tensors_close(emb_extra[extra_tokens:], emb)

    def test_3d(self):
        embed_dim, spatial_size, temporal_size = 16, 4, 3
        embed_dim_temporal = embed_dim // 4

        emb = get_3d_sincos_pos_embed(embed_dim, spatial_size, temporal_size)

        assert emb.shape == (temporal_size, spatial_size * spatial_size, embed_dim)
        # the first quarter encodes the frame and is shared by every token of that frame
        temporal = get_1d_sincos_pos_embed_from_grid(embed_dim_temporal, torch.arange(temporal_size).float())
        assert_tensors_close(emb[:, :, :embed_dim_temporal], temporal[:, None].expand(-1, spatial_size**2, -1))
        # the rest encodes the spatial position and is shared by every frame
        spatial = get_2d_sincos_pos_embed(embed_dim - embed_dim_temporal, spatial_size, base_size=spatial_size)
        assert_tensors_close(emb[:, :, embed_dim_temporal:], spatial[None].expand(temporal_size, -1, -1))

    def test_3d_tuple_spatial_size(self):
        emb = get_3d_sincos_pos_embed(16, (2, 3), 4)

        assert emb.shape == (4, 6, 16)

    def test_3d_interpolation_scale(self):
        embed_dim, spatial_size, temporal_size = 16, 4, 3
        embed_dim_temporal = embed_dim // 4

        emb = get_3d_sincos_pos_embed(
            embed_dim, spatial_size, temporal_size, spatial_interpolation_scale=2.0, temporal_interpolation_scale=4.0
        )

        temporal = get_1d_sincos_pos_embed_from_grid(embed_dim_temporal, torch.arange(temporal_size).float() / 4.0)
        assert_tensors_close(emb[:, 0, :embed_dim_temporal], temporal)
        spatial = get_2d_sincos_pos_embed(
            embed_dim - embed_dim_temporal, spatial_size, base_size=spatial_size, interpolation_scale=2.0
        )
        assert_tensors_close(emb[0, :, embed_dim_temporal:], spatial)

    def test_3d_embed_dim_not_divisible_by_4_raises(self):
        with pytest.raises(ValueError, match="divisible by 4"):
            get_3d_sincos_pos_embed(18, 4, 3)


class TestRotaryPosEmbed:
    def test_1d_complex(self):
        dim, num_pos = 8, 5

        freqs_cis = get_1d_rotary_pos_embed(dim, num_pos)

        assert freqs_cis.shape == (num_pos, dim // 2)
        assert freqs_cis.dtype == torch.complex64
        assert_tensors_close(freqs_cis.abs(), torch.ones(num_pos, dim // 2))
        # the first frequency is 1
        pos = torch.arange(num_pos).float()
        assert_tensors_close(freqs_cis[:, 0].real, pos.cos())
        assert_tensors_close(freqs_cis[:, 0].imag, pos.sin())

    @pytest.mark.parametrize("pos", [np.arange(5), torch.arange(5)], ids=["numpy", "torch"])
    def test_1d_pos_types(self, pos):
        assert_tensors_close(
            torch.view_as_real(get_1d_rotary_pos_embed(8, pos)), torch.view_as_real(get_1d_rotary_pos_embed(8, 5))
        )

    def test_1d_use_real(self):
        dim, num_pos = 8, 5
        freqs_cis = get_1d_rotary_pos_embed(dim, num_pos)

        cos, sin = get_1d_rotary_pos_embed(dim, num_pos, use_real=True)

        assert cos.shape == sin.shape == (num_pos, dim)
        assert_tensors_close(cos, freqs_cis.real.repeat_interleave(2, dim=1))
        assert_tensors_close(sin, freqs_cis.imag.repeat_interleave(2, dim=1))

    def test_1d_use_real_without_repeat_interleave(self):
        dim, num_pos = 8, 5
        freqs_cis = get_1d_rotary_pos_embed(dim, num_pos)

        cos, sin = get_1d_rotary_pos_embed(dim, num_pos, use_real=True, repeat_interleave_real=False)

        assert cos.shape == sin.shape == (num_pos, dim)
        assert_tensors_close(cos, torch.cat([freqs_cis.real, freqs_cis.real], dim=-1))
        assert_tensors_close(sin, torch.cat([freqs_cis.imag, freqs_cis.imag], dim=-1))

    def test_1d_factors(self):
        dim = 8
        pos = torch.arange(5).float()

        cos_linear, sin_linear = get_1d_rotary_pos_embed(dim, pos, use_real=True, linear_factor=2.0)
        cos_expected, sin_expected = get_1d_rotary_pos_embed(dim, pos / 2.0, use_real=True)
        assert_tensors_close(cos_linear, cos_expected)
        assert_tensors_close(sin_linear, sin_expected)

        cos_ntk, sin_ntk = get_1d_rotary_pos_embed(dim, pos, use_real=True, ntk_factor=2.0)
        cos_expected, sin_expected = get_1d_rotary_pos_embed(dim, pos, use_real=True, theta=20000.0)
        assert_tensors_close(cos_ntk, cos_expected)
        assert_tensors_close(sin_ntk, sin_expected)

    def test_1d_freqs_dtype(self):
        pos = torch.arange(5).float()

        cos, sin = get_1d_rotary_pos_embed(8, pos, use_real=True, freqs_dtype=torch.float64)
        cos_expected, sin_expected = get_1d_rotary_pos_embed(8, pos, use_real=True)

        assert cos.dtype == sin.dtype == torch.float32
        assert_tensors_close(cos, cos_expected)
        assert_tensors_close(sin, sin_expected)

    def test_1d_odd_dim_raises(self):
        with pytest.raises(AssertionError):
            get_1d_rotary_pos_embed(7, 5)

    def test_2d_from_grid_use_real(self):
        embed_dim = 8
        grid = randn(2, 3, 5)

        cos, sin = get_2d_rotary_pos_embed_from_grid(embed_dim, grid, use_real=True)

        assert cos.shape == sin.shape == (15, embed_dim)
        cos_0, sin_0 = get_1d_rotary_pos_embed(embed_dim // 2, grid[0].reshape(-1), use_real=True)
        cos_1, sin_1 = get_1d_rotary_pos_embed(embed_dim // 2, grid[1].reshape(-1), use_real=True)
        assert_tensors_close(cos, torch.cat([cos_0, cos_1], dim=1))
        assert_tensors_close(sin, torch.cat([sin_0, sin_1], dim=1))

    def test_2d_from_grid_complex(self):
        embed_dim = 8
        grid = randn(2, 3, 5)

        emb = get_2d_rotary_pos_embed_from_grid(embed_dim, grid)

        assert emb.shape == (15, embed_dim // 2)
        assert emb.dtype == torch.complex64
        cos, _ = get_2d_rotary_pos_embed_from_grid(embed_dim, grid, use_real=True)
        assert_tensors_close(emb.real, cos[:, ::2])

    def test_2d(self):
        embed_dim, height, width = 8, 2, 3

        cos, sin = get_2d_rotary_pos_embed(embed_dim, ((0, 0), (height, width)), (height, width))

        assert cos.shape == sin.shape == (height * width, embed_dim)
        # tokens are in row-major order: the first half encodes the column, the second half encodes the row
        rows = torch.arange(height, dtype=torch.float32).repeat_interleave(width)
        cols = torch.arange(width, dtype=torch.float32).repeat(height)
        cos_cols, sin_cols = get_1d_rotary_pos_embed(embed_dim // 2, cols, use_real=True)
        cos_rows, sin_rows = get_1d_rotary_pos_embed(embed_dim // 2, rows, use_real=True)
        assert_tensors_close(cos, torch.cat([cos_cols, cos_rows], dim=1))
        assert_tensors_close(sin, torch.cat([sin_cols, sin_rows], dim=1))

    def test_2d_complex(self):
        embed_dim, height, width = 8, 2, 3
        crops_coords = ((0, 0), (height, width))

        emb = get_2d_rotary_pos_embed(embed_dim, crops_coords, (height, width), use_real=False)

        assert emb.shape == (height * width, embed_dim // 2)
        assert emb.dtype == torch.complex64
        cos, sin = get_2d_rotary_pos_embed(embed_dim, crops_coords, (height, width))
        assert_tensors_close(emb.real, cos[:, ::2])
        assert_tensors_close(emb.imag, sin[:, ::2])

    def test_2d_lumina(self):
        embed_dim, height, width = 8, 2, 3

        emb = get_2d_rotary_pos_embed_lumina(embed_dim, height, width)

        assert emb.shape == (height, width, embed_dim // 2)
        assert emb.dtype == torch.complex64
        # row and column frequencies are interleaved along the last dimension
        emb_h = get_1d_rotary_pos_embed(embed_dim // 2, height)
        emb_w = get_1d_rotary_pos_embed(embed_dim // 2, width)
        assert_tensors_close(
            torch.view_as_real(emb[:, :, 0::2]), torch.view_as_real(emb_h[:, None].expand(-1, width, -1))
        )
        assert_tensors_close(
            torch.view_as_real(emb[:, :, 1::2]), torch.view_as_real(emb_w[None].expand(height, -1, -1))
        )

    def test_2d_lumina_factors(self):
        embed_dim, height, width = 8, 2, 3

        emb = get_2d_rotary_pos_embed_lumina(embed_dim, height, width, linear_factor=2.0, ntk_factor=3.0)

        emb_h = get_1d_rotary_pos_embed(embed_dim // 2, height, linear_factor=2.0, ntk_factor=3.0)
        assert_tensors_close(torch.view_as_real(emb[:, 0, 0::2]), torch.view_as_real(emb_h))

    def test_3d(self):
        embed_dim, height, width, num_frames = 16, 2, 3, 4
        dim_t, dim_h, dim_w = embed_dim // 4, embed_dim // 8 * 3, embed_dim // 8 * 3

        cos, sin = get_3d_rotary_pos_embed(embed_dim, ((0, 0), (height, width)), (height, width), num_frames)

        assert cos.shape == sin.shape == (num_frames * height * width, embed_dim)
        for emb, index in ((cos, 0), (sin, 1)):
            emb = emb.reshape(num_frames, height, width, embed_dim)
            emb_t, emb_h, emb_w = emb.split([dim_t, dim_h, dim_w], dim=-1)
            expected_t = get_1d_rotary_pos_embed(dim_t, torch.arange(num_frames).float(), use_real=True)[index]
            expected_h = get_1d_rotary_pos_embed(dim_h, torch.arange(height).float(), use_real=True)[index]
            expected_w = get_1d_rotary_pos_embed(dim_w, torch.arange(width).float(), use_real=True)[index]
            assert_tensors_close(emb_t, expected_t[:, None, None].expand(-1, height, width, -1))
            assert_tensors_close(emb_h, expected_h[None, :, None].expand(num_frames, -1, width, -1))
            assert_tensors_close(emb_w, expected_w[None, None, :].expand(num_frames, height, -1, -1))

    def test_3d_slice_grid_type(self):
        embed_dim, height, width, num_frames = 16, 2, 3, 4

        cos, sin = get_3d_rotary_pos_embed(
            embed_dim, None, (height, width), num_frames, grid_type="slice", max_size=(height + 2, width + 2)
        )
        cos_expected, sin_expected = get_3d_rotary_pos_embed(
            embed_dim, ((0, 0), (height, width)), (height, width), num_frames
        )

        assert_tensors_close(cos, cos_expected)
        assert_tensors_close(sin, sin_expected)

    def test_3d_invalid_arguments_raise(self):
        with pytest.raises(ValueError, match="use_real"):
            get_3d_rotary_pos_embed(16, ((0, 0), (2, 3)), (2, 3), 4, use_real=False)
        with pytest.raises(ValueError, match="grid_type"):
            get_3d_rotary_pos_embed(16, ((0, 0), (2, 3)), (2, 3), 4, grid_type="invalid")

    def test_3d_allegro(self):
        embed_dim, height, width, num_frames = 12, 2, 3, 4
        interpolation_scale = (2.0, 3.0, 4.0)

        freqs_t, freqs_h, freqs_w, grid_t, grid_h, grid_w = get_3d_rotary_pos_embed_allegro(
            embed_dim, ((0, 0), (height, width)), (height, width), num_frames, interpolation_scale=interpolation_scale
        )

        assert_tensors_close(grid_t, torch.arange(num_frames).float())
        assert_tensors_close(grid_h, torch.arange(height).float())
        assert_tensors_close(grid_w, torch.arange(width).float())
        for freqs, grid, scale in zip((freqs_t, freqs_h, freqs_w), (grid_t, grid_h, grid_w), interpolation_scale):
            cos, sin = freqs
            assert cos.shape == sin.shape == (len(grid), embed_dim // 3)
            cos_expected, sin_expected = get_1d_rotary_pos_embed(
                embed_dim // 3, grid / scale, use_real=True, repeat_interleave_real=False
            )
            assert_tensors_close(cos, cos_expected)
            assert_tensors_close(sin, sin_expected)


class TestApplyRotaryEmb:
    batch_size = 2
    num_heads = 3
    seq_len = 5
    dim = 8

    def test_use_real(self):
        x = randn(self.batch_size, self.num_heads, self.seq_len, self.dim)
        freqs_cis = get_1d_rotary_pos_embed(self.dim, self.seq_len, use_real=True)

        out = apply_rotary_emb(x, freqs_cis)

        assert out.shape == x.shape
        # position 0 is not rotated and a rotation preserves the norm
        assert_tensors_close(out[:, :, 0], x[:, :, 0])
        assert_tensors_close(out.norm(dim=-1), x.norm(dim=-1))
        assert not torch.allclose(out[:, :, 1:], x[:, :, 1:])

    def test_use_real_matches_complex(self):
        x = randn(self.batch_size, self.seq_len, self.num_heads, self.dim)
        freqs_cis = get_1d_rotary_pos_embed(self.dim, self.seq_len)
        freqs_cos_sin = get_1d_rotary_pos_embed(self.dim, self.seq_len, use_real=True)

        out_complex = apply_rotary_emb(x, freqs_cis[None], use_real=False)
        out_real = apply_rotary_emb(x, freqs_cos_sin, sequence_dim=1)

        assert_tensors_close(out_real, out_complex)

    def test_use_real_unbind_dim(self):
        x = randn(self.batch_size, self.num_heads, self.seq_len, self.dim)
        freqs_interleaved = get_1d_rotary_pos_embed(self.dim, self.seq_len, use_real=True)
        freqs_concatenated = get_1d_rotary_pos_embed(
            self.dim, self.seq_len, use_real=True, repeat_interleave_real=False
        )

        def interleaved_to_concatenated(t):
            return torch.cat([t[..., 0::2], t[..., 1::2]], dim=-1)

        out = apply_rotary_emb(x, freqs_interleaved, use_real_unbind_dim=-1)
        out_concatenated = apply_rotary_emb(interleaved_to_concatenated(x), freqs_concatenated, use_real_unbind_dim=-2)

        assert_tensors_close(out_concatenated, interleaved_to_concatenated(out))

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
    def test_use_real_keeps_input_dtype(self, dtype):
        x = randn(self.batch_size, self.num_heads, self.seq_len, self.dim)
        freqs_cis = get_1d_rotary_pos_embed(self.dim, self.seq_len, use_real=True)

        out = apply_rotary_emb(x.to(dtype), freqs_cis)

        assert out.dtype == dtype
        assert_tensors_close(out.float(), apply_rotary_emb(x, freqs_cis), atol=5e-2, rtol=5e-2)

    def test_invalid_arguments_raise(self):
        x = randn(self.batch_size, self.num_heads, self.seq_len, self.dim)
        freqs_cis = get_1d_rotary_pos_embed(self.dim, self.seq_len, use_real=True)

        with pytest.raises(ValueError, match="sequence_dim"):
            apply_rotary_emb(x, freqs_cis, sequence_dim=3)
        with pytest.raises(ValueError, match="use_real_unbind_dim"):
            apply_rotary_emb(x, freqs_cis, use_real_unbind_dim=0)

    def test_allegro(self):
        dim, height, width, num_frames = 12, 2, 3, 4
        seq_len = num_frames * height * width
        x = randn(self.batch_size, self.num_heads, seq_len, dim)
        *freqs, grid_t, grid_h, grid_w = get_3d_rotary_pos_embed_allegro(
            dim, ((0, 0), (height, width)), (height, width), num_frames
        )
        positions = torch.cartesian_prod(grid_t, grid_h, grid_w).long().T
        positions = [pos[None].expand(self.batch_size, -1) for pos in positions]

        out = apply_rotary_emb_allegro(x, freqs, positions)

        assert out.shape == x.shape
        # each third of the channels is rotated by its own axis
        for out_axis, x_axis, (cos, sin), pos in zip(out.chunk(3, dim=-1), x.chunk(3, dim=-1), freqs, positions):
            expected = apply_rotary_emb(x_axis, (cos[pos[0]], sin[pos[0]]), use_real_unbind_dim=-2)
            assert_tensors_close(out_axis, expected)

    def test_allegro_zero_positions(self):
        dim, seq_len = 12, 6
        x = randn(self.batch_size, self.num_heads, seq_len, dim)
        *freqs, _, _, _ = get_3d_rotary_pos_embed_allegro(dim, ((0, 0), (2, 3)), (2, 3), 4)
        positions = [torch.zeros(self.batch_size, seq_len, dtype=torch.long)] * 3

        out = apply_rotary_emb_allegro(x, freqs, positions)

        assert_tensors_close(out, x)


class TestFourierEmbedsFromBoundingBox:
    def test_fourier_embeds(self):
        embed_dim, batch_size, num_boxes = 8, 2, 3
        box = torch.rand(batch_size, num_boxes, 4, generator=torch.Generator().manual_seed(0))

        emb = get_fourier_embeds_from_boundingbox(embed_dim, box)

        assert emb.shape == (batch_size, num_boxes, embed_dim * 2 * 4)
        # for each frequency, the sines of the 4 coordinates are followed by their cosines
        emb = emb.reshape(batch_size, num_boxes, embed_dim, 2, 4)
        freqs = 100 ** (torch.arange(embed_dim) / embed_dim)
        angles = freqs[None, None, :, None] * box[:, :, None, :]
        assert_tensors_close(emb[:, :, :, 0], angles.sin())
        assert_tensors_close(emb[:, :, :, 1], angles.cos())
