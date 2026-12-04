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

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from ...configuration_utils import ConfigMixin, register_to_config
from ...loaders import FromOriginalModelMixin
from ...utils import BaseOutput
from ..attention import AttentionMixin, AttentionModuleMixin
from ..attention_dispatch import dispatch_attention_fn
from ..modeling_utils import ModelMixin


@dataclass
class KandinskyImageSRTransformer3DModelOutput(BaseOutput):
    r"""
    The output of [`KandinskyImageSRTransformer3DModel`].

    Args:
        sample (`torch.Tensor` of shape `(batch_size, num_frames, height, width, out_visual_dim)`):
            The predicted flow velocity of the latent.
    """

    sample: torch.Tensor


# Tokens per axis the RoPE tables cover, as in Kandinsky 5.
ROPE_MAX_POSITIONS = 128


# Copied from diffusers.models.transformers.transformer_kandinsky.get_freqs
def get_freqs(dim, max_period=10000.0):
    freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=dim, dtype=torch.float32) / dim)
    return freqs


# Copied from diffusers.models.transformers.transformer_kandinsky6.apply_rotary
def apply_rotary(x: Tensor, rope: Tensor) -> Tensor:
    """RoPE apply in fp32 (rope tables are fp32), cast back to ``x.dtype``."""
    x_ = x.reshape(*x.shape[:-1], -1, 1, 2).float()
    return (rope.float() * x_).sum(dim=-1).reshape(*x.shape).to(dtype=x.dtype)


# Copied from diffusers.models.transformers.transformer_kandinsky.Kandinsky5VisualEmbeddings with Kandinsky5->KandinskyImageSR
class KandinskyImageSRVisualEmbeddings(nn.Module):
    def __init__(self, visual_dim, model_dim, patch_size):
        super().__init__()
        self.patch_size = patch_size
        self.in_layer = nn.Linear(math.prod(patch_size) * visual_dim, model_dim)

    def forward(self, x) -> torch.Tensor:
        batch_size, duration, height, width, dim = x.shape
        x = (
            x.view(
                batch_size,
                duration // self.patch_size[0],
                self.patch_size[0],
                height // self.patch_size[1],
                self.patch_size[1],
                width // self.patch_size[2],
                self.patch_size[2],
                dim,
            )
            .permute(0, 1, 3, 5, 2, 4, 6, 7)
            .flatten(4, 7)
        )
        return self.in_layer(x)


# Adapted from diffusers.models.transformers.transformer_kandinsky.Kandinsky5RoPE3D without the position scale factors,
# which are always 1 for ImageSR.
class KandinskyImageSRRoPE3D(nn.Module):
    def __init__(self, axes_dims: tuple[int, int, int]):
        super().__init__()
        for i, axes_dim in enumerate(axes_dims):
            freq = get_freqs(axes_dim // 2)
            pos = torch.arange(ROPE_MAX_POSITIONS, dtype=freq.dtype)
            self.register_buffer(f"args_{i}", torch.outer(pos, freq), persistent=False)

    def forward(self, shape: torch.Size, pos: list[Tensor]) -> Tensor:
        batch_size, duration, height, width = shape
        args_t = self.args_0[pos[0]]
        args_h = self.args_1[pos[1]]
        args_w = self.args_2[pos[2]]

        args = torch.cat(
            [
                args_t.view(1, duration, 1, 1, -1).repeat(batch_size, 1, height, width, 1),
                args_h.view(1, 1, height, 1, -1).repeat(batch_size, duration, 1, width, 1),
                args_w.view(1, 1, 1, width, -1).repeat(batch_size, duration, height, 1, 1),
            ],
            dim=-1,
        )
        cosine = torch.cos(args)
        sine = torch.sin(args)
        rope = torch.stack([cosine, -sine, sine, cosine], dim=-1)
        rope = rope.view(*rope.shape[:-1], 2, 2)
        return rope.unsqueeze(-4)


# Copied from diffusers.models.transformers.transformer_kandinsky.Kandinsky5Modulation with Kandinsky5->KandinskyImageSR
class KandinskyImageSRModulation(nn.Module):
    def __init__(self, time_dim, model_dim, num_params):
        super().__init__()
        self.activation = nn.SiLU()
        self.out_layer = nn.Linear(time_dim, num_params * model_dim)
        self.out_layer.weight.data.zero_()
        self.out_layer.bias.data.zero_()

    def forward(self, x) -> torch.Tensor:
        return self.out_layer(self.activation(x))


# Adapted from diffusers.models.transformers.transformer_kandinsky.Kandinsky5AttnProcessor: self-attention only,
# without the text cross-attention and NABLA sparse-attention paths that the ImageSR checkpoints never take.
class KandinskyImageSRAttnProcessor:
    """Full self-attention over the visual tokens with Kandinsky 5 query/key RMSNorm and 3D RoPE."""

    _attention_backend = None
    _parallel_config = None

    def __call__(self, attn: "KandinskyImageSRAttention", hidden_states: Tensor, rotary_emb: Tensor) -> Tensor:
        query = attn.to_query(hidden_states).unflatten(-1, (attn.num_heads, -1))
        key = attn.to_key(hidden_states).unflatten(-1, (attn.num_heads, -1))
        value = attn.to_value(hidden_states).unflatten(-1, (attn.num_heads, -1))
        query = attn.query_norm(query.float()).type_as(query)
        key = attn.key_norm(key.float()).type_as(key)
        query = apply_rotary(query, rotary_emb)
        key = apply_rotary(key, rotary_emb)

        hidden_states = dispatch_attention_fn(
            query,
            key,
            value,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        return attn.out_layer(hidden_states.flatten(-2, -1))


# Adapted from diffusers.models.transformers.transformer_kandinsky.Kandinsky5Attention without the unused
# `encoder_hidden_states` and `sparse_params` inputs.
class KandinskyImageSRAttention(nn.Module, AttentionModuleMixin):
    _default_processor_cls = KandinskyImageSRAttnProcessor
    _available_processors = [KandinskyImageSRAttnProcessor]
    # The projections keep the Kandinsky 5 checkpoint names (`to_query`, ...), which QKV fusion does not handle.
    _supports_qkv_fusion = False

    def __init__(self, num_channels: int, head_dim: int):
        super().__init__()
        if num_channels % head_dim:
            raise ValueError(f"`num_channels` ({num_channels}) must be divisible by `head_dim` ({head_dim}).")
        self.num_heads = num_channels // head_dim
        self.to_query = nn.Linear(num_channels, num_channels, bias=True)
        self.to_key = nn.Linear(num_channels, num_channels, bias=True)
        self.to_value = nn.Linear(num_channels, num_channels, bias=True)
        self.query_norm = nn.RMSNorm(head_dim)
        self.key_norm = nn.RMSNorm(head_dim)
        self.out_layer = nn.Linear(num_channels, num_channels, bias=True)
        self.set_processor(self._default_processor_cls())

    def forward(self, hidden_states: Tensor, rotary_emb: Tensor) -> Tensor:
        return self.processor(self, hidden_states, rotary_emb)


# Copied from diffusers.models.transformers.transformer_kandinsky.Kandinsky5FeedForward with Kandinsky5->KandinskyImageSR
class KandinskyImageSRFeedForward(nn.Module):
    def __init__(self, dim, ff_dim):
        super().__init__()
        self.in_layer = nn.Linear(dim, ff_dim, bias=False)
        self.activation = nn.GELU()
        self.out_layer = nn.Linear(ff_dim, dim, bias=False)

    def forward(self, x) -> torch.Tensor:
        return self.out_layer(self.activation(self.in_layer(x)))


# Adapted from diffusers.models.transformers.transformer_kandinsky.Kandinsky5OutLayer without the unused `text_embed`
# input.
class KandinskyImageSROutLayer(nn.Module):
    def __init__(self, model_dim: int, time_dim: int, visual_dim: int, patch_size: tuple[int, int, int]):
        super().__init__()
        self.patch_size = patch_size
        self.modulation = KandinskyImageSRModulation(time_dim, model_dim, 2)
        self.norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.out_layer = nn.Linear(model_dim, math.prod(patch_size) * visual_dim, bias=True)

    def forward(self, visual_embed: Tensor, time_embed: Tensor) -> Tensor:
        shift, scale = torch.chunk(self.modulation(time_embed).unsqueeze(dim=1), 2, dim=-1)

        visual_embed = (
            self.norm(visual_embed.float()) * (scale.float()[:, None, None] + 1.0) + shift.float()[:, None, None]
        ).type_as(visual_embed)

        hidden_states = self.out_layer(visual_embed)

        batch_size, duration, height, width, _ = hidden_states.shape
        return (
            hidden_states.view(
                batch_size,
                duration,
                height,
                width,
                -1,
                self.patch_size[0],
                self.patch_size[1],
                self.patch_size[2],
            )
            .permute(0, 1, 5, 2, 6, 3, 7, 4)
            .flatten(1, 2)
            .flatten(2, 3)
            .flatten(3, 4)
        )


class KandinskyImageSRTransformerBlock(nn.Module):
    """
    Kandinsky 5 visual block whose text cross-attention and modulation are replaced by tables precomputed for the zero
    text conditioning at every supported timestep.
    """

    def __init__(self, model_dim: int, ff_dim: int, head_dim: int, num_timesteps: int):
        super().__init__()
        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.self_attention = KandinskyImageSRAttention(model_dim, head_dim)
        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feed_forward = KandinskyImageSRFeedForward(model_dim, ff_dim)
        self.register_buffer("visual_modulation_table", torch.zeros(num_timesteps, 6 * model_dim))
        self.register_buffer("xattn_bias_table", torch.zeros(num_timesteps, model_dim))

    def forward(self, visual_embed: Tensor, rope: Tensor, timestep_indices: Tensor) -> Tensor:
        modulation = self.visual_modulation_table.index_select(0, timestep_indices).unsqueeze(1)
        self_attn_params, ff_params = modulation.chunk(2, dim=-1)

        shift, scale, gate = torch.chunk(self_attn_params, 3, dim=-1)
        visual_out = (self.self_attention_norm(visual_embed.float()) * (scale.float() + 1.0) + shift.float()).type_as(
            visual_embed
        )
        visual_out = self.self_attention(visual_out, rotary_emb=rope)
        visual_embed = (visual_embed.float() + gate.float() * visual_out.float()).type_as(visual_embed)

        xattn_bias = self.xattn_bias_table.index_select(0, timestep_indices).unsqueeze(1)
        visual_embed = (visual_embed.float() + xattn_bias.float()).type_as(visual_embed)

        shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
        visual_out = (self.feed_forward_norm(visual_embed.float()) * (scale.float() + 1.0) + shift.float()).type_as(
            visual_embed
        )
        visual_out = self.feed_forward(visual_out)
        return (visual_embed.float() + gate.float() * visual_out.float()).type_as(visual_embed)


class KandinskyImageSRTransformer3DModel(ModelMixin, ConfigMixin, FromOriginalModelMixin, AttentionMixin):
    r"""
    The Kandinsky ImageSR 2.0 transformer: a text-free Kandinsky 5 diffusion transformer that predicts the flow
    velocity of a low-quality image latent.

    The model is conditioned only on the timestep. The time embedding, the per-block modulation and the contribution of
    the zero-text cross-attention are stored as tables with one row per supported timestep, so only the timesteps
    listed in `baked_timesteps` are valid inputs.

    Args:
        in_visual_dim (`int`, defaults to `16`):
            Number of latent channels of the input.
        out_visual_dim (`int`, defaults to `16`):
            Number of latent channels of the output.
        time_dim (`int`, defaults to `512`):
            Dimension of the time embedding.
        patch_size (`tuple[int, int, int]`, defaults to `(1, 2, 2)`):
            Temporal, height and width patch sizes.
        model_dim (`int`, defaults to `2560`):
            Hidden dimension of the transformer blocks.
        ff_dim (`int`, defaults to `10240`):
            Hidden dimension of the feed-forward layers.
        num_visual_blocks (`int`, defaults to `50`):
            Number of transformer blocks.
        axes_dims (`tuple[int, int, int]`, defaults to `(32, 48, 48)`):
            RoPE dimensions of the temporal, height and width axes. Their sum is the attention head dimension.
        baked_timesteps (`tuple[float, ...]`):
            Flow timesteps in `(0, 1)` with a precomputed table row.
        baked_latent_size (`int`, defaults to `128`):
            Latent tile size the tables were computed for. The pipeline uses it to choose its tile size.
    """

    _supports_gradient_checkpointing = True
    _no_split_modules = ["KandinskyImageSRTransformerBlock"]
    _repeated_blocks = ["KandinskyImageSRTransformerBlock"]
    _keep_in_fp32_modules = ["modulation", "time_embed_table", "xattn_bias_table"]

    @register_to_config
    def __init__(
        self,
        in_visual_dim: int = 16,
        out_visual_dim: int = 16,
        time_dim: int = 512,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        model_dim: int = 2560,
        ff_dim: int = 10240,
        num_visual_blocks: int = 50,
        axes_dims: tuple[int, int, int] = (32, 48, 48),
        baked_timesteps: tuple[float, ...] = (
            0.005,
            0.01,
            0.015,
            0.02,
            0.025,
            0.035,
            0.05,
            0.07,
            0.086,
            0.1,
            0.118,
            0.134,
            0.15,
            0.17,
            0.18,
            0.1885,
            0.207,
            0.21,
            0.2255,
            0.244,
            0.27,
            0.278,
            0.3,
            0.312,
            0.346,
            0.38,
        ),
        baked_latent_size: int = 128,
    ) -> None:
        super().__init__()
        head_dim = sum(axes_dims)
        num_timesteps = len(baked_timesteps)

        self.visual_embeddings = KandinskyImageSRVisualEmbeddings(in_visual_dim, model_dim, patch_size)
        self.visual_rope_embeddings = KandinskyImageSRRoPE3D(axes_dims)
        self.visual_transformer_blocks = nn.ModuleList(
            [
                KandinskyImageSRTransformerBlock(model_dim, ff_dim, head_dim, num_timesteps)
                for _ in range(num_visual_blocks)
            ]
        )
        self.out_layer = KandinskyImageSROutLayer(model_dim, time_dim, out_visual_dim, patch_size)
        self.register_buffer("time_embed_table", torch.zeros(num_timesteps, time_dim))

        self.gradient_checkpointing = False

    def forward(
        self,
        hidden_states: Tensor,
        timestep: Tensor,
        return_dict: bool = True,
    ) -> KandinskyImageSRTransformer3DModelOutput | tuple[Tensor]:
        r"""
        Args:
            hidden_states (`torch.Tensor` of shape `(batch_size, num_frames, height, width, in_visual_dim)`):
                The low-quality image latent.
            timestep (`torch.Tensor` of shape `(batch_size,)`):
                Flow timestep scaled to `[0, 1000]`. Each value selects the closest entry of `baked_timesteps`; the
                caller is responsible for passing one of those values.
            return_dict (`bool`, defaults to `True`):
                Whether to return a [`KandinskyImageSRTransformer3DModelOutput`] instead of a plain tuple.

        Returns:
            [`KandinskyImageSRTransformer3DModelOutput`] or `tuple`:
                The predicted flow velocity; a one-element tuple when `return_dict=False`.
        """
        baked_timesteps = torch.tensor(self.config.baked_timesteps, device=timestep.device, dtype=torch.float32)
        timestep_indices = (timestep.float()[:, None] / 1000.0 - baked_timesteps[None]).abs().argmin(dim=1)
        time_embed = self.time_embed_table.index_select(0, timestep_indices)

        visual_embed = self.visual_embeddings(hidden_states)
        visual_shape = visual_embed.shape[:-1]
        rope_positions = [torch.arange(size, device=hidden_states.device) for size in visual_shape[1:]]
        visual_rope = self.visual_rope_embeddings(visual_shape, rope_positions)
        visual_embed = visual_embed.flatten(1, 3)
        visual_rope = visual_rope.flatten(1, 3)

        for block in self.visual_transformer_blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                visual_embed = self._gradient_checkpointing_func(block, visual_embed, visual_rope, timestep_indices)
            else:
                visual_embed = block(visual_embed, visual_rope, timestep_indices)

        visual_embed = visual_embed.reshape(*visual_shape, -1)
        output = self.out_layer(visual_embed, time_embed)

        if not return_dict:
            return (output,)
        return KandinskyImageSRTransformer3DModelOutput(sample=output)
