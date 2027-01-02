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

import json
import logging
import os
import tempfile
import unittest.mock as mock
import uuid
from types import SimpleNamespace

import pytest
import requests_mock
import torch
from huggingface_hub import ModelCard, delete_repo, snapshot_download, try_to_load_from_cache
from huggingface_hub.utils import HfHubHTTPError, is_jinja_available
from safetensors.torch import save_file

from diffusers.models import FluxTransformer2DModel, SD3Transformer2DModel, UNet2DConditionModel
from diffusers.models.model_loading_utils import _load_shard_file_tp

from ..others.test_utils import TOKEN, USER, is_staging_test
from ..testing_utils import (
    CaptureLogger,
    require_torch_accelerator,
    torch_device,
)


class TestModelUtils:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("keep_in_fp32_modules", [None, ["keep"]])
    def test_tensor_parallel_loading_preserves_dtype(self, tmp_path, dtype, keep_in_fp32_modules):
        with torch.device("meta"):
            model = torch.nn.ModuleDict({name: torch.nn.Linear(2, 2, dtype=dtype) for name in ("keep", "other")})
        state_dict = {
            name: torch.arange(param.numel()).reshape(param.shape) / 10 for name, param in model.state_dict().items()
        }
        checkpoint = tmp_path / "model.safetensors"
        save_file(state_dict, checkpoint)

        tp_config = SimpleNamespace(_device=torch.device("cpu"), _mesh=SimpleNamespace(device_type="cpu"))
        _load_shard_file_tp(
            checkpoint,
            model,
            model.state_dict(),
            tp_shard_specs={},
            tp_config=tp_config,
            dtype=dtype,
            keep_in_fp32_modules=keep_in_fp32_modules,
            unexpected_keys=[],
        )

        for name, param in model.named_parameters():
            expected_dtype = torch.float32 if keep_in_fp32_modules and name.startswith("keep.") else dtype
            assert param.dtype == expected_dtype
            torch.testing.assert_close(param, state_dict[name].to(expected_dtype), rtol=0, atol=0)

    def test_missing_key_loading_warning_message(self):
        logger = logging.getLogger("diffusers.models.modeling_utils")
        with CaptureLogger(logger) as cap_logger:
            UNet2DConditionModel.from_pretrained("hf-internal-testing/stable-diffusion-broken", subfolder="unet")

        # make sure that error message states what keys are missing
        assert "conv_out.bias" in cap_logger.out

    @pytest.mark.parametrize(
        "repo_id, subfolder, use_local",
        [
            ("hf-internal-testing/tiny-stable-diffusion-pipe-variants-all-kinds", "unet", False),
            ("hf-internal-testing/tiny-stable-diffusion-pipe-variants-all-kinds", "unet", True),
            ("hf-internal-testing/tiny-sd-unet-with-sharded-ckpt", None, False),
            ("hf-internal-testing/tiny-sd-unet-with-sharded-ckpt", None, True),
        ],
    )
    def test_variant_sharded_ckpt_legacy_format_raises_warning(self, repo_id, subfolder, use_local):
        def load_model(path):
            kwargs = {"variant": "fp16"}
            if subfolder:
                kwargs["subfolder"] = subfolder
            return UNet2DConditionModel.from_pretrained(path, **kwargs)

        with pytest.warns(FutureWarning) as warning:
            if use_local:
                with tempfile.TemporaryDirectory() as tmpdirname:
                    tmpdirname = snapshot_download(repo_id=repo_id)
                    _ = load_model(tmpdirname)
            else:
                _ = load_model(repo_id)

        warning_messages = " ".join(str(w.message) for w in warning)
        assert "This serialization format is now deprecated to standardize the serialization" in warning_messages

    # Local tests are already covered down below.
    @pytest.mark.parametrize(
        "repo_id, subfolder, variant",
        [
            ("hf-internal-testing/tiny-sd-unet-sharded-latest-format", None, "fp16"),
            ("hf-internal-testing/tiny-sd-unet-sharded-latest-format-subfolder", "unet", "fp16"),
            ("hf-internal-testing/tiny-sd-unet-sharded-no-variants", None, None),
            ("hf-internal-testing/tiny-sd-unet-sharded-no-variants-subfolder", "unet", None),
        ],
    )
    def test_variant_sharded_ckpt_loads_from_hub(self, repo_id, subfolder, variant):
        def load_model():
            kwargs = {}
            if variant:
                kwargs["variant"] = variant
            if subfolder:
                kwargs["subfolder"] = subfolder
            return UNet2DConditionModel.from_pretrained(repo_id, **kwargs)

        assert load_model()

    def test_cached_files_are_used_when_no_internet(self):
        # A mock response for an HTTP head request to emulate server down
        response_mock = mock.Mock()
        response_mock.status_code = 500
        response_mock.headers = {}
        response_mock.raise_for_status.side_effect = HfHubHTTPError("Server down", response=mock.Mock())
        response_mock.json.return_value = {}

        # Download this model to make sure it's in the cache.
        orig_model = UNet2DConditionModel.from_pretrained(
            "hf-internal-testing/tiny-stable-diffusion-torch", subfolder="unet"
        )

        # Under the mock environment we get a 500 error when trying to reach the model.
        with mock.patch("requests.request", return_value=response_mock):
            # Download this model to make sure it's in the cache.
            model = UNet2DConditionModel.from_pretrained(
                "hf-internal-testing/tiny-stable-diffusion-torch", subfolder="unet", local_files_only=True
            )

        for p1, p2 in zip(orig_model.parameters(), model.parameters()):
            if p1.data.ne(p2.data).sum() > 0:
                assert False, "Parameters not the same!"

    def test_local_files_only_with_sharded_checkpoint(self):
        repo_id = "hf-internal-testing/tiny-flux-sharded"
        error_response = mock.Mock(status_code=500, headers={}, json=mock.Mock(return_value={}))
        # `resolve_revision` inspects `error.response.status_code` to tell a Hub outage from a definitive answer,
        # so the raised error has to carry the response itself.
        error_response.raise_for_status = mock.Mock(side_effect=HfHubHTTPError("Server down", response=error_response))
        client_mock = mock.Mock()
        client_mock.get.return_value = error_response

        with tempfile.TemporaryDirectory() as tmpdir:
            model = FluxTransformer2DModel.from_pretrained(repo_id, subfolder="transformer", cache_dir=tmpdir)

            with mock.patch("huggingface_hub.hf_api.get_session", return_value=client_mock):
                # Should fail with local_files_only=False (network required)
                # We would make a network call with model_info
                with pytest.raises(OSError):
                    FluxTransformer2DModel.from_pretrained(
                        repo_id, subfolder="transformer", cache_dir=tmpdir, local_files_only=False
                    )

                # Should succeed with local_files_only=True (uses cache)
                # model_info call skipped
                local_model = FluxTransformer2DModel.from_pretrained(
                    repo_id, subfolder="transformer", cache_dir=tmpdir, local_files_only=True
                )

            assert all(torch.equal(p1, p2) for p1, p2 in zip(model.parameters(), local_model.parameters())), (
                "Model parameters don't match!"
            )

            # Remove a shard file
            cached_shard_file = try_to_load_from_cache(
                repo_id, filename="transformer/diffusion_pytorch_model-00001-of-00002.safetensors", cache_dir=tmpdir
            )
            os.remove(cached_shard_file)

            # Attempting to load from cache should raise an error
            with pytest.raises(OSError) as context:
                FluxTransformer2DModel.from_pretrained(
                    repo_id, subfolder="transformer", cache_dir=tmpdir, local_files_only=True
                )

            # Verify error mentions the missing shard. `huggingface_hub>=1.22.0` reports it via
            # `IncompleteSnapshotError` (repo-relative path), older versions via diffusers' own check on the
            # cached folder (absolute path), so match on the shard's filename.
            error_msg = str(context.value)
            assert os.path.basename(cached_shard_file) in error_msg, (
                f"Expected error about missing shard, got: {error_msg}"
            )

    @pytest.mark.skip(reason="Flaky behaviour on CI. Re-enable after migrating to new runners")
    @pytest.mark.skipif(torch_device == "mps", reason="Test not supported for MPS.")
    def test_one_request_upon_cached(self):
        use_safetensors = False

        with tempfile.TemporaryDirectory() as tmpdirname:
            with requests_mock.mock(real_http=True) as m:
                UNet2DConditionModel.from_pretrained(
                    "hf-internal-testing/tiny-stable-diffusion-torch",
                    subfolder="unet",
                    cache_dir=tmpdirname,
                    use_safetensors=use_safetensors,
                )

            download_requests = [r.method for r in m.request_history]
            assert download_requests.count("HEAD") == 3, (
                "3 HEAD requests one for config, one for model, and one for shard index file."
            )
            assert download_requests.count("GET") == 2, "2 GET requests one for config, one for model"

            with requests_mock.mock(real_http=True) as m:
                UNet2DConditionModel.from_pretrained(
                    "hf-internal-testing/tiny-stable-diffusion-torch",
                    subfolder="unet",
                    cache_dir=tmpdirname,
                    use_safetensors=use_safetensors,
                )

            cache_requests = [r.method for r in m.request_history]
            assert "HEAD" == cache_requests[0] and len(cache_requests) == 2, (
                "We should call only `model_info` to check for commit hash and  knowing if shard index is present."
            )

    def test_weight_overwrite(self):
        with tempfile.TemporaryDirectory() as tmpdirname, pytest.raises(ValueError) as error_context:
            UNet2DConditionModel.from_pretrained(
                "hf-internal-testing/tiny-stable-diffusion-torch",
                subfolder="unet",
                cache_dir=tmpdirname,
                in_channels=9,
            )

        # make sure that error message states what keys are missing
        assert "Cannot load" in str(error_context.value)

        with tempfile.TemporaryDirectory() as tmpdirname:
            model = UNet2DConditionModel.from_pretrained(
                "hf-internal-testing/tiny-stable-diffusion-torch",
                subfolder="unet",
                cache_dir=tmpdirname,
                in_channels=9,
                low_cpu_mem_usage=False,
                ignore_mismatched_sizes=True,
            )

        assert model.config.in_channels == 9

    @require_torch_accelerator
    def test_keep_modules_in_fp32(self):
        r"""
        A simple tests to check if the modules under `_keep_in_fp32_modules` are kept in fp32 when we load the model in fp16/bf16
        Also ensures if inference works.
        """
        fp32_modules = SD3Transformer2DModel._keep_in_fp32_modules

        for torch_dtype in [torch.bfloat16, torch.float16]:
            SD3Transformer2DModel._keep_in_fp32_modules = ["proj_out"]

            model = SD3Transformer2DModel.from_pretrained(
                "hf-internal-testing/tiny-sd3-pipe", subfolder="transformer", torch_dtype=torch_dtype
            ).to(torch_device)

            for name, module in model.named_modules():
                if isinstance(module, torch.nn.Linear):
                    if name in model._keep_in_fp32_modules:
                        assert module.weight.dtype == torch.float32
                    else:
                        assert module.weight.dtype == torch_dtype

        def get_dummy_inputs():
            batch_size = 2
            num_channels = 4
            height = width = embedding_dim = 32
            pooled_embedding_dim = embedding_dim * 2
            sequence_length = 154

            hidden_states = torch.randn((batch_size, num_channels, height, width)).to(torch_device)
            encoder_hidden_states = torch.randn((batch_size, sequence_length, embedding_dim)).to(torch_device)
            pooled_prompt_embeds = torch.randn((batch_size, pooled_embedding_dim)).to(torch_device)
            timestep = torch.randint(0, 1000, size=(batch_size,)).to(torch_device)

            return {
                "hidden_states": hidden_states,
                "encoder_hidden_states": encoder_hidden_states,
                "pooled_projections": pooled_prompt_embeds,
                "timestep": timestep,
            }

        # test if inference works.
        with torch.no_grad() and torch.amp.autocast(torch_device, dtype=torch_dtype):
            input_dict_for_transformer = get_dummy_inputs()
            model_inputs = {
                k: v.to(device=torch_device) for k, v in input_dict_for_transformer.items() if not isinstance(v, bool)
            }
            model_inputs.update({k: v for k, v in input_dict_for_transformer.items() if k not in model_inputs})
            _ = model(**model_inputs)

        SD3Transformer2DModel._keep_in_fp32_modules = fp32_modules

    @pytest.mark.parametrize("variant", ["ema", None])
    def test_save_pretrained_preserves_other_variant_shards(self, variant):
        """Saving default weights into a directory that holds a sharded checkpoint must not
        delete that checkpoint's shards or leave a stale index behind. Regression for
        prefix-based cleanup matching another variant's shards / a formerly-sharded default."""
        from diffusers import UNet2DModel

        def build():
            return UNet2DModel(
                sample_size=32,
                in_channels=3,
                out_channels=3,
                block_out_channels=(4, 8),
                norm_num_groups=2,
                down_block_types=("DownBlock2D", "AttnDownBlock2D"),
                up_block_types=("AttnUpBlock2D", "UpBlock2D"),
            )

        model = build()
        with tempfile.TemporaryDirectory() as path:
            model.save_pretrained(path, variant=variant, max_shard_size="50KB")
            UNet2DModel.from_pretrained(path, variant=variant)
            # A subsequent default (unsharded) save must leave the first checkpoint reloadable.
            model.save_pretrained(path, max_shard_size="100MB")
            reloaded = UNet2DModel.from_pretrained(path, variant=variant)
            assert all(torch.equal(p1, p2) for p1, p2 in zip(model.parameters(), reloaded.parameters()))


@is_staging_test
class TestModelPushToHub:
    identifier = uuid.uuid4()
    repo_id = f"test-model-{identifier}"
    org_repo_id = f"valid_org/{repo_id}-org"

    def test_push_to_hub(self):
        model = UNet2DConditionModel(
            block_out_channels=(32, 64),
            layers_per_block=2,
            sample_size=32,
            in_channels=4,
            out_channels=4,
            down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
            up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
            cross_attention_dim=32,
        )
        model.push_to_hub(self.repo_id, token=TOKEN)

        new_model = UNet2DConditionModel.from_pretrained(f"{USER}/{self.repo_id}")
        for p1, p2 in zip(model.parameters(), new_model.parameters()):
            assert torch.equal(p1, p2)

        # Push to hub via save_pretrained to a separate repo. Reusing `self.repo_id` after
        # deleting it makes the staging server's LFS GC reject the next commit with
        # "LFS pointer pointed to a file that does not exist" when the model bytes are identical.
        save_repo_id = f"{self.repo_id}-saved"
        with tempfile.TemporaryDirectory() as tmp_dir:
            model.save_pretrained(tmp_dir, repo_id=save_repo_id, push_to_hub=True, token=TOKEN)

        new_model = UNet2DConditionModel.from_pretrained(f"{USER}/{save_repo_id}")
        for p1, p2 in zip(model.parameters(), new_model.parameters()):
            assert torch.equal(p1, p2)

        # Reset repos
        delete_repo(token=TOKEN, repo_id=self.repo_id)
        delete_repo(save_repo_id, token=TOKEN)

    def test_push_to_hub_in_organization(self):
        model = UNet2DConditionModel(
            block_out_channels=(32, 64),
            layers_per_block=2,
            sample_size=32,
            in_channels=4,
            out_channels=4,
            down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
            up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
            cross_attention_dim=32,
        )
        model.push_to_hub(self.org_repo_id, token=TOKEN)

        new_model = UNet2DConditionModel.from_pretrained(self.org_repo_id)
        for p1, p2 in zip(model.parameters(), new_model.parameters()):
            assert torch.equal(p1, p2)

        # Push to hub via save_pretrained to a separate repo. Reusing `self.org_repo_id` after
        # deleting it makes the staging server's LFS GC reject the next commit with
        # "LFS pointer pointed to a file that does not exist" when the model bytes are identical.
        save_org_repo_id = f"{self.org_repo_id}-saved"
        with tempfile.TemporaryDirectory() as tmp_dir:
            model.save_pretrained(tmp_dir, push_to_hub=True, token=TOKEN, repo_id=save_org_repo_id)

        new_model = UNet2DConditionModel.from_pretrained(save_org_repo_id)
        for p1, p2 in zip(model.parameters(), new_model.parameters()):
            assert torch.equal(p1, p2)

        # Reset repos
        delete_repo(token=TOKEN, repo_id=self.org_repo_id)
        delete_repo(save_org_repo_id, token=TOKEN)

    @pytest.mark.skipif(
        not is_jinja_available(),
        reason="Model card tests cannot be performed without Jinja installed.",
    )
    def test_push_to_hub_library_name(self):
        model = UNet2DConditionModel(
            block_out_channels=(32, 64),
            layers_per_block=2,
            sample_size=32,
            in_channels=4,
            out_channels=4,
            down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
            up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
            cross_attention_dim=32,
        )
        # Use a method-unique repo to avoid recycling a name that `test_push_to_hub` just deleted,
        # which the staging server rejects with an LFS pointer error.
        repo_id = f"test-model-library-name-{uuid.uuid4()}"
        model.push_to_hub(repo_id, token=TOKEN)

        model_card = ModelCard.load(f"{USER}/{repo_id}", token=TOKEN).data
        assert model_card.library_name == "diffusers"

        # Reset repo
        delete_repo(repo_id, token=TOKEN)


class TestFromPretrainedOfflineShard:
    """HF_HUB_OFFLINE=1 must behave like local_files_only=True in
    _get_checkpoint_shard_files: the model_info pre-check is skipped and
    snapshot_download is told to stay local (#14952)."""

    REPO = "hf-internal-testing/tiny-flux-sharded"

    def _make_cache(self, cache_dir):
        """A real Hub cache layout: refs/main -> snapshots/<sha>/ files."""
        sha = "0123456789abcdef0123456789abcdef01234567"
        snapshot = cache_dir / "models--hf-internal-testing--tiny-flux-sharded" / "snapshots" / sha
        snapshot.mkdir(parents=True)
        (cache_dir / "models--hf-internal-testing--tiny-flux-sharded" / "refs").mkdir(parents=True)
        (cache_dir / "models--hf-internal-testing--tiny-flux-sharded" / "refs" / "main").write_text(sha)
        with open(snapshot / "diffusion_pytorch_model.safetensors.index.json", "w") as f:
            json.dump({"metadata": {}, "weight_map": {"linear.weight": "shard-00001-of-00002.safetensors"}}, f)
        with open(snapshot / "shard-00001-of-00002.safetensors", "wb") as f:
            f.write(b"0" * 8)
        return snapshot

    def _make_index(self, tmp_path):
        index_path = tmp_path / "diffusion_pytorch_model.safetensors.index.json"
        with open(index_path, "w") as f:
            json.dump({"metadata": {}, "weight_map": {"linear.weight": "shard-00001-of-00002.safetensors"}}, f)
        return index_path

    def test_offline_mode_skips_hub_precheck_and_stays_local(self, tmp_path, monkeypatch):
        """End to end against a real Hub cache: an offline run of a fully
        cached sharded checkpoint resolves the shard without touching the
        network, even though the pre-check alone would raise."""
        import huggingface_hub

        from diffusers.utils import hub_utils

        index_path = self._make_index(tmp_path)
        snapshot = self._make_cache(tmp_path / "hub")

        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        monkeypatch.setattr(hub_utils, "HF_HUB_OFFLINE", True)
        monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)

        shard_filenames, _ = hub_utils._get_checkpoint_shard_files(
            self.REPO, str(index_path), cache_dir=str(tmp_path / "hub")
        )

        assert len(shard_filenames) == 1
        assert os.path.dirname(os.path.realpath(shard_filenames[0])) == str(snapshot.resolve())

    def test_offline_mode_on_a_cold_cache_raises_offline_mode_is_enabled(self, tmp_path, monkeypatch):
        """The same offline call without a cache must fail with Hub's own
        OfflineModeIsEnabled, not a confusing network error."""
        import huggingface_hub

        from diffusers.utils import hub_utils

        index_path = self._make_index(tmp_path)

        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        monkeypatch.setattr(hub_utils, "HF_HUB_OFFLINE", True)
        monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)

        with pytest.raises(huggingface_hub.errors.OfflineModeIsEnabled):
            hub_utils._get_checkpoint_shard_files(self.REPO, str(index_path), cache_dir=str(tmp_path / "hub"))

    def test_online_mode_keeps_the_hub_precheck(self, tmp_path):
        from diffusers.utils import hub_utils

        index_path = self._make_index(tmp_path)
        sibling = mock.Mock(rfilename="shard-00001-of-00002.safetensors")
        with (
            mock.patch.object(hub_utils, "HF_HUB_OFFLINE", False),
            mock.patch.object(hub_utils, "model_info", return_value=mock.Mock(siblings=[sibling])) as model_info_mock,
            mock.patch.object(hub_utils, "snapshot_download", return_value=str(tmp_path)),
        ):
            hub_utils._get_checkpoint_shard_files(self.REPO, str(index_path))

        model_info_mock.assert_called_once()
