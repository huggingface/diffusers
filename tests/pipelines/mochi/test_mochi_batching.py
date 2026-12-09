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

import importlib.util
import os
import types

import torch

from diffusers import MochiPipeline
from diffusers.models.transformers.transformer_mochi import MochiTransformerBlock


class _FakeTokenizer:
    """Pads each prompt to `max_length`; the prompt "a" * n gets n real tokens."""

    def __call__(self, prompt, padding="max_length", max_length=8, **kwargs):
        lengths = [len(p) for p in prompt]
        width = max_length if padding == "max_length" else max(lengths)
        mask = torch.tensor([[1] * n + [0] * (width - n) for n in lengths])
        return types.SimpleNamespace(input_ids=mask.clone(), attention_mask=mask)


class _FakeTextEncoder:
    dtype = torch.float32

    def __call__(self, input_ids, attention_mask=None):
        # The hidden state of every token is the number of real tokens in its prompt.
        lengths = attention_mask.sum(dim=1, keepdim=True).float()
        return (lengths.unsqueeze(-1).expand(-1, input_ids.shape[1], 4).clone(),)


def _load_stg_example():
    path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "examples", "community", "pipeline_stg_mochi.py")
    spec = importlib.util.spec_from_file_location("pipeline_stg_mochi", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestMochiBatching:
    def _check_mask_matches_embeddings(self, pipeline_class):
        pipe = object.__new__(pipeline_class)
        pipe.tokenizer = _FakeTokenizer()
        pipe.text_encoder = _FakeTextEncoder()
        pipe.register_to_config(force_zeros_for_empty_prompt=False)

        # Two prompts of different lengths, each repeated twice.
        embeds, mask = pipe._get_t5_prompt_embeds(
            ["aa", "aaaa"], num_videos_per_prompt=2, max_sequence_length=8, device=torch.device("cpu")
        )

        assert mask.shape[0] == embeds.shape[0]
        # Every row of the mask has to belong to the prompt its embedding was computed from.
        assert mask.sum(dim=1).tolist() == embeds[:, 0, 0].long().tolist()
        assert mask.sum(dim=1).tolist() == [2, 2, 4, 4]

    def test_mochi_pipeline_prompt_mask_follows_embedding_order(self):
        self._check_mask_matches_embeddings(MochiPipeline)

    def test_stg_example_prompt_mask_follows_embedding_order(self):
        self._check_mask_matches_embeddings(_load_stg_example().MochiSTGPipeline)

    def test_stg_block_restores_only_the_perturbed_group(self):
        forward_with_stg = _load_stg_example().forward_with_stg

        torch.manual_seed(0)
        block = MochiTransformerBlock(
            dim=16, num_attention_heads=2, attention_head_dim=8, pooled_projection_dim=16
        ).eval()

        for batch_size in (1, 2, 3):
            # The batch is [unconditional, conditional, perturbed], each group `batch_size` rows.
            hidden_states = torch.randn(3 * batch_size, 4, 16)
            encoder_hidden_states = torch.randn(3 * batch_size, 3, 16)
            temb = torch.randn(3 * batch_size, 16)
            mask = torch.ones(3 * batch_size, 3, dtype=torch.bool)
            ptb = slice(2 * batch_size, None)

            with torch.no_grad():
                expected_h, expected_e = block(
                    hidden_states.clone(), encoder_hidden_states.clone(), temb, encoder_attention_mask=mask
                )
                expected_h[ptb] = hidden_states[ptb]
                expected_e[ptb] = encoder_hidden_states[ptb]
                out_h, out_e = forward_with_stg(
                    block, hidden_states.clone(), encoder_hidden_states.clone(), temb, encoder_attention_mask=mask
                )

            assert torch.allclose(out_h, expected_h, atol=1e-5), f"hidden_states, batch_size={batch_size}"
            assert torch.allclose(out_e, expected_e, atol=1e-5), f"encoder_hidden_states, batch_size={batch_size}"
