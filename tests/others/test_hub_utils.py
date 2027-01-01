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
import builtins
import json
import os

import pytest

from diffusers.utils.hub_utils import (
    _get_checkpoint_shard_files,
    load_or_create_model_card,
    populate_model_card,
)


class TestCreateModelCard:
    def test_generate_model_card_with_library_name(self, tmp_path):
        file_path = tmp_path / "README.md"
        file_path.write_text("---\nlibrary_name: foo\n---\nContent\n")
        model_card = load_or_create_model_card(file_path)
        populate_model_card(model_card)
        assert model_card.data.library_name == "foo"


class TestGetCheckpointShardFiles:
    def _write_index(self, model_dir, shard_filename):
        index = {"metadata": {"total_size": 1}, "weight_map": {"w": shard_filename}}
        index_filename = os.path.join(model_dir, "diffusion_pytorch_model.safetensors.index.json")
        with open(index_filename, "w") as f:
            json.dump(index, f)
        return index_filename

    def test_rejects_parent_directory_traversal(self, tmp_path):
        model_dir = os.path.join(tmp_path, "model")
        os.makedirs(model_dir)
        index_filename = self._write_index(model_dir, "../secret/SECRET.safetensors")
        with pytest.raises(ValueError):
            _get_checkpoint_shard_files(model_dir, index_filename)

    def test_rejects_absolute_path(self, tmp_path):
        model_dir = os.path.join(tmp_path, "model")
        os.makedirs(model_dir)
        index_filename = self._write_index(model_dir, os.path.join(tmp_path, "secret", "SECRET.safetensors"))
        with pytest.raises(ValueError):
            _get_checkpoint_shard_files(model_dir, index_filename)

    def test_rejects_subdirectory_component(self, tmp_path):
        model_dir = os.path.join(tmp_path, "model")
        os.makedirs(model_dir)
        index_filename = self._write_index(model_dir, "sub/shard.safetensors")
        with pytest.raises(ValueError):
            _get_checkpoint_shard_files(model_dir, index_filename)

    def test_reads_utf8_index_file(self, tmp_path, monkeypatch):
        model_dir = os.path.join(tmp_path, "model")
        os.makedirs(model_dir)
        shard_path = os.path.join(model_dir, "shard.safetensors")
        with open(shard_path, "wb"):
            pass
        index = {"metadata": {"total_size": 1}, "weight_map": {"café.weight": "shard.safetensors"}}
        index_filename = os.path.join(model_dir, "diffusion_pytorch_model.safetensors.index.json")
        with open(index_filename, "w", encoding="utf-8") as f:
            json.dump(index, f, ensure_ascii=False)

        # Force a non-UTF-8 fallback encoding so this regression test fails on UTF-8 CI runners too
        # if `encoding="utf-8"` is ever removed from `_get_checkpoint_shard_files`.
        real_open = builtins.open

        def open_with_ascii_default(file, mode="r", *args, **kwargs):
            is_index = isinstance(file, (str, os.PathLike)) and os.fspath(file) == index_filename
            if is_index and "b" not in mode and kwargs.get("encoding") is None:
                kwargs["encoding"] = "ascii"
            return real_open(file, mode, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", open_with_ascii_default)

        shard_filenames, sharded_metadata = _get_checkpoint_shard_files(model_dir, index_filename)
        assert shard_filenames == [shard_path]
        assert sharded_metadata["all_checkpoint_keys"] == ["café.weight"]
