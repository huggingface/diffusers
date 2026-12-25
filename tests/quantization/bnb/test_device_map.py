# coding=utf-8
# Copyright 2026 The HuggingFace Team Inc.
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
import logging

import pytest
import torch

from diffusers import BitsAndBytesConfig
from diffusers.quantizers.bitsandbytes import BnB4BitDiffusersQuantizer, BnB8BitDiffusersQuantizer
from diffusers.quantizers.bitsandbytes.bnb_quantizer import logger

from ...testing_utils import is_bitsandbytes, is_quantization


@is_quantization
@is_bitsandbytes
@pytest.mark.parametrize("quantizer_cls", [BnB4BitDiffusersQuantizer, BnB8BitDiffusersQuantizer])
class TestBnBDeviceMap:
    @pytest.mark.parametrize("device", ["cuda:1", "xpu:2", "mps"])
    def test_default_device_map(self, quantizer_cls, device, monkeypatch, caplog):
        monkeypatch.setattr(torch.xpu, "is_available", lambda: device.startswith("xpu"))
        monkeypatch.setattr(torch.mps, "is_available", lambda: device == "mps")
        monkeypatch.setattr(torch.xpu, "current_device", lambda: 2)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
        quantizer = quantizer_cls(BitsAndBytesConfig())

        monkeypatch.setattr(logging.getLogger("diffusers"), "propagate", True)
        with caplog.at_level(logging.INFO, logger=logger.name):
            device_map = quantizer.update_device_map(None)

        assert device_map == {"": device}
        assert any(
            record.levelno == logging.INFO and f"Setting device_map to {device_map}" in record.message
            for record in caplog.records
        )
        assert "{current_device}" not in caplog.text

    def test_explicit_device_map(self, quantizer_cls):
        quantizer = quantizer_cls(BitsAndBytesConfig())
        device_map = {"": "cpu"}

        assert quantizer.update_device_map(device_map) is device_map
        assert device_map == {"": "cpu"}
