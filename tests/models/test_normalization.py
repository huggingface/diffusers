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


import unittest
from unittest.mock import patch

import torch

from diffusers.models.normalization import RMSNorm


class RMSNormTests(unittest.TestCase):
    @staticmethod
    def _reference(hidden_states, weight, bias, eps):
        input_dtype = hidden_states.dtype
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + eps)

        if weight is not None:
            if weight.dtype in [torch.float16, torch.bfloat16]:
                hidden_states = hidden_states.to(weight.dtype)
            hidden_states = hidden_states * weight
            if bias is not None:
                hidden_states = hidden_states + bias
        else:
            hidden_states = hidden_states.to(input_dtype)

        return hidden_states

    def test_native_rms_norm_matches_reference(self):
        for elementwise_affine, bias in [(False, False), (True, False), (True, True)]:
            with self.subTest(elementwise_affine=elementwise_affine, bias=bias):
                module = RMSNorm(16, eps=1e-6, elementwise_affine=elementwise_affine, bias=bias)
                actual_input = torch.randn(2, 4, 16, requires_grad=True)
                expected_input = actual_input.detach().clone().requires_grad_(True)
                expected_weight = None if module.weight is None else module.weight.detach().clone().requires_grad_(True)
                expected_bias = None if module.bias is None else module.bias.detach().clone().requires_grad_(True)

                with patch("torch.nn.functional.rms_norm", wraps=torch.nn.functional.rms_norm) as rms_norm:
                    actual = module(actual_input)
                expected = self._reference(expected_input, expected_weight, expected_bias, module.eps)

                rms_norm.assert_called_once()
                torch.testing.assert_close(actual, expected)

                actual.sum().backward()
                expected.sum().backward()
                torch.testing.assert_close(actual_input.grad, expected_input.grad)
                if elementwise_affine:
                    torch.testing.assert_close(module.weight.grad, expected_weight.grad)
                if bias:
                    torch.testing.assert_close(module.bias.grad, expected_bias.grad)

                expected_keys = {"weight"} if elementwise_affine else set()
                if bias:
                    expected_keys.add("bias")
                self.assertEqual(set(module.state_dict()), expected_keys)

    def test_mixed_dtype_preserves_output_dtype(self):
        for input_dtype, parameter_dtype in [
            (torch.bfloat16, torch.float32),
            (torch.float32, torch.bfloat16),
        ]:
            with self.subTest(input_dtype=input_dtype, parameter_dtype=parameter_dtype):
                module = RMSNorm(16, eps=1e-6).to(dtype=parameter_dtype)
                hidden_states = torch.randn(2, 4, 16, dtype=input_dtype)

                with patch("torch.nn.functional.rms_norm", wraps=torch.nn.functional.rms_norm) as rms_norm:
                    actual = module(hidden_states)
                expected = self._reference(hidden_states, module.weight, module.bias, module.eps)

                rms_norm.assert_not_called()
                self.assertEqual(actual.dtype, expected.dtype)
                torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
