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
                hidden_states = torch.randn(2, 4, 16)

                with patch("torch.nn.functional.rms_norm", wraps=torch.nn.functional.rms_norm) as rms_norm:
                    with torch.no_grad():
                        actual = module(hidden_states)
                expected = self._reference(hidden_states, module.weight, module.bias, module.eps)

                rms_norm.assert_called_once()
                torch.testing.assert_close(actual, expected)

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
                    with torch.no_grad():
                        actual = module(hidden_states)
                expected = self._reference(hidden_states, module.weight, module.bias, module.eps)

                rms_norm.assert_not_called()
                self.assertEqual(actual.dtype, expected.dtype)
                torch.testing.assert_close(actual, expected)

    def test_non_affine_uses_runtime_width(self):
        module = RMSNorm(16, eps=1e-6, elementwise_affine=False)

        for dtype in [torch.float32, torch.float16, torch.bfloat16]:
            for width in [8, 32]:
                for strided in [False, True]:
                    with self.subTest(dtype=dtype, width=width, strided=strided):
                        hidden_states = torch.randn(2, 3, 2 * width, dtype=dtype)
                        if strided:
                            hidden_states = hidden_states[..., ::2]
                        else:
                            hidden_states = hidden_states[..., :width].contiguous()

                        with patch("torch.nn.functional.rms_norm", wraps=torch.nn.functional.rms_norm) as rms_norm:
                            with torch.no_grad():
                                actual = module(hidden_states)
                        expected = self._reference(hidden_states, None, None, module.eps)

                        rms_norm.assert_called_once()
                        self.assertEqual(actual.shape, hidden_states.shape)
                        self.assertEqual(actual.dtype, hidden_states.dtype)
                        torch.testing.assert_close(actual, expected)

    def test_training_preserves_legacy_gradients(self):
        for dtype in [torch.float32, torch.float16, torch.bfloat16]:
            with self.subTest(dtype=dtype):
                module = RMSNorm(16, eps=1e-6, bias=True).to(dtype=dtype)
                actual_input = torch.randn(2, 4, 16, dtype=dtype, requires_grad=True)
                expected_input = actual_input.detach().clone().requires_grad_(True)
                expected_weight = module.weight.detach().clone().requires_grad_(True)
                expected_bias = module.bias.detach().clone().requires_grad_(True)

                with patch("torch.nn.functional.rms_norm", wraps=torch.nn.functional.rms_norm) as rms_norm:
                    actual = module(actual_input)
                expected = self._reference(expected_input, expected_weight, expected_bias, module.eps)

                rms_norm.assert_not_called()
                torch.testing.assert_close(actual, expected)
                actual.float().sum().backward()
                expected.float().sum().backward()
                torch.testing.assert_close(actual_input.grad, expected_input.grad)
                torch.testing.assert_close(module.weight.grad, expected_weight.grad)
                torch.testing.assert_close(module.bias.grad, expected_bias.grad)

    def test_native_low_precision_inference_matches_reference(self):
        for dtype, tolerance in [
            (torch.float16, 2e-3),
            (torch.bfloat16, 2e-2),
        ]:
            with self.subTest(dtype=dtype):
                module = RMSNorm(32, eps=1e-6).to(dtype=dtype)
                hidden_states = torch.randn(2, 4, 32, dtype=dtype)

                with patch("torch.nn.functional.rms_norm", wraps=torch.nn.functional.rms_norm) as rms_norm:
                    with torch.no_grad():
                        actual = module(hidden_states)
                expected = self._reference(hidden_states, module.weight, module.bias, module.eps)

                rms_norm.assert_called_once()
                torch.testing.assert_close(actual.float(), expected.float(), atol=tolerance, rtol=tolerance)


if __name__ == "__main__":
    unittest.main()
