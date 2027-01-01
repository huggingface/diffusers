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
import os
import shutil

import pytest
import torch
from huggingface_hub import snapshot_download

from diffusers import AutoModel, ControlNetModel, ModularPipeline, UNet2DConditionModel
from diffusers.modular_pipelines.modular_pipeline_utils import ComponentSpec
from diffusers.utils import logging

from ..testing_utils import CaptureLogger


class TestAutoModelLoadIdTagging:
    def test_automodel_tags_load_id(self):
        model = AutoModel.from_pretrained("hf-internal-testing/tiny-stable-diffusion-xl-pipe", subfolder="unet")

        assert hasattr(model, "_diffusers_load_id"), "Model should have _diffusers_load_id attribute"
        assert model._diffusers_load_id != "null", "_diffusers_load_id should not be 'null'"

        # Verify load_id contains the expected fields
        load_id = model._diffusers_load_id
        assert "hf-internal-testing/tiny-stable-diffusion-xl-pipe" in load_id
        assert "unet" in load_id

    def test_automodel_update_components(self):
        pipe = ModularPipeline.from_pretrained("hf-internal-testing/tiny-stable-diffusion-xl-pipe")
        pipe.load_components(dtype=torch.float32)

        auto_model = AutoModel.from_pretrained("hf-internal-testing/tiny-stable-diffusion-xl-pipe", subfolder="unet")

        pipe.update_components(unet=auto_model)

        assert pipe.unet is auto_model

        assert "unet" in pipe._component_specs
        spec = pipe._component_specs["unet"]
        assert spec.pretrained_model_name_or_path == "hf-internal-testing/tiny-stable-diffusion-xl-pipe"
        assert spec.subfolder == "unet"

    def test_load_components_loads_local_single_file_path(self, tmp_path):
        pipe = ModularPipeline.from_pretrained("hf-internal-testing/tiny-stable-diffusion-xl-pipe")

        model = ControlNetModel.from_pretrained("hf-internal-testing/tiny-controlnet")
        model.save_pretrained(tmp_path)

        local_ckpt_path = str(tmp_path / "diffusion_pytorch_model.safetensors")

        pipe._component_specs["controlnet"] = ComponentSpec(
            name="controlnet",
            type_hint=ControlNetModel,
            pretrained_model_name_or_path=local_ckpt_path,
        )
        pipe.load_components(names="controlnet", config=str(tmp_path))

        assert pipe.controlnet is not None
        assert isinstance(pipe.controlnet, ControlNetModel)
        assert pipe._component_specs["controlnet"].pretrained_model_name_or_path == local_ckpt_path
        assert getattr(pipe.controlnet, "_diffusers_load_id", None) not in (None, "null")


class TestLoadComponentsSkipBehavior:
    def test_load_components_skips_already_loaded(self):
        pipe = ModularPipeline.from_pretrained("hf-internal-testing/tiny-stable-diffusion-xl-pipe")
        pipe.load_components(dtype=torch.float32)

        original_unet = pipe.unet

        pipe.load_components()

        # Verify that the unet is the same object (not reloaded)
        assert pipe.unet is original_unet, "load_components should skip already loaded components"

    def test_load_components_selective_loading(self):
        pipe = ModularPipeline.from_pretrained("hf-internal-testing/tiny-stable-diffusion-xl-pipe")

        pipe.load_components(names="unet", dtype=torch.float32)

        # Verify only requested component was loaded.
        assert hasattr(pipe, "unet")
        assert pipe.unet is not None
        assert getattr(pipe, "vae", None) is None

    def test_load_components_selective_loading_incremental(self):
        """Loading a subset of components should not affect already-loaded components."""
        pipe = ModularPipeline.from_pretrained("hf-internal-testing/tiny-stable-diffusion-xl-pipe")

        pipe.load_components(names="unet", dtype=torch.float32)
        pipe.load_components(names="text_encoder", dtype=torch.float32)

        assert hasattr(pipe, "unet")
        assert pipe.unet is not None
        assert hasattr(pipe, "text_encoder")
        assert pipe.text_encoder is not None

    def test_load_components_skips_invalid_pretrained_path(self):
        pipe = ModularPipeline.from_pretrained("hf-internal-testing/tiny-stable-diffusion-xl-pipe")

        pipe._component_specs["test_component"] = ComponentSpec(
            name="test_component",
            type_hint=torch.nn.Module,
            pretrained_model_name_or_path=None,
            default_creation_method="from_pretrained",
        )
        pipe.load_components(dtype=torch.float32)

        # Verify test_component was not loaded
        assert not hasattr(pipe, "test_component") or pipe.test_component is None


class TestCustomModelSavePretrained:
    @pytest.mark.parametrize("overwrite_modular_index", [True, False])
    def test_save_pretrained_updates_index_for_local_model(self, tmp_path, overwrite_modular_index):
        """A component without _diffusers_load_id (custom/local model) is rewritten to the save directory in both
        modes; other components' specs follow `overwrite_modular_index`."""
        pipe = ModularPipeline.from_pretrained("hf-internal-testing/tiny-stable-diffusion-xl-pipe")
        pipe.load_components(dtype=torch.float32)

        pipe.unet._diffusers_load_id = "null"

        save_dir = str(tmp_path / "my-pipeline")
        pipe.save_pretrained(save_dir, overwrite_modular_index=overwrite_modular_index)

        with open(os.path.join(save_dir, "modular_model_index.json")) as f:
            index = json.load(f)

        _library, _cls, unet_spec = index["unet"]
        assert unet_spec["pretrained_model_name_or_path"] == save_dir
        assert unet_spec["subfolder"] == "unet"

        _library, _cls, vae_spec = index["vae"]
        expected_vae = save_dir if overwrite_modular_index else "hf-internal-testing/tiny-stable-diffusion-xl-pipe"
        assert vae_spec["pretrained_model_name_or_path"] == expected_vae

    def test_save_pretrained_roundtrip_with_local_model(self, tmp_path):
        """A pipeline with a custom/local model should be saveable and re-loadable with identical outputs."""
        pipe = ModularPipeline.from_pretrained("hf-internal-testing/tiny-stable-diffusion-xl-pipe")
        pipe.load_components(dtype=torch.float32)

        pipe.unet._diffusers_load_id = "null"

        original_state_dict = pipe.unet.state_dict()

        save_dir = str(tmp_path / "my-pipeline")
        pipe.save_pretrained(save_dir)

        loaded_pipe = ModularPipeline.from_pretrained(save_dir)
        loaded_pipe.load_components(dtype=torch.float32)

        assert loaded_pipe.unet is not None
        assert loaded_pipe.unet.__class__.__name__ == pipe.unet.__class__.__name__

        loaded_state_dict = loaded_pipe.unet.state_dict()
        assert set(original_state_dict.keys()) == set(loaded_state_dict.keys())
        for key in original_state_dict:
            assert torch.equal(original_state_dict[key], loaded_state_dict[key]), f"Mismatch in {key}"

    @pytest.mark.parametrize("overwrite_modular_index", [True, False])
    def test_save_pretrained_updates_index_for_model_with_no_load_id(self, tmp_path, overwrite_modular_index):
        """testing the workflow of update the pipeline with a custom model and save the pipeline,
        the modular_model_index.json should point to the save directory in both modes."""
        pipe = ModularPipeline.from_pretrained("hf-internal-testing/tiny-stable-diffusion-xl-pipe")
        pipe.load_components(dtype=torch.float32)

        unet = UNet2DConditionModel.from_pretrained(
            "hf-internal-testing/tiny-stable-diffusion-xl-pipe", subfolder="unet"
        )
        assert not hasattr(unet, "_diffusers_load_id")

        pipe.update_components(unet=unet)

        save_dir = str(tmp_path / "my-pipeline")
        pipe.save_pretrained(save_dir, overwrite_modular_index=overwrite_modular_index)

        with open(os.path.join(save_dir, "modular_model_index.json")) as f:
            index = json.load(f)

        _library, _cls, unet_spec = index["unet"]
        assert unet_spec["pretrained_model_name_or_path"] == save_dir
        assert unet_spec["subfolder"] == "unet"

        _library, _cls, vae_spec = index["vae"]
        expected_vae = save_dir if overwrite_modular_index else "hf-internal-testing/tiny-stable-diffusion-xl-pipe"
        assert vae_spec["pretrained_model_name_or_path"] == expected_vae

    def test_save_pretrained_default_writes_self_contained_local_copy(self, tmp_path):
        """By default the saved index points at the save directory, so the copy reloads offline; a component
        that was never loaded is not saved and keeps its recorded spec."""
        pipe = ModularPipeline.from_pretrained("hf-internal-testing/tiny-stable-diffusion-xl-pipe")
        pipe.load_components(names=["unet"], dtype=torch.float32)

        save_dir = str(tmp_path / "my-pipeline")
        pipe.save_pretrained(save_dir)

        with open(os.path.join(save_dir, "modular_model_index.json")) as f:
            index = json.load(f)

        _library, _cls, unet_spec = index["unet"]
        assert unet_spec["pretrained_model_name_or_path"] == save_dir
        assert unet_spec["subfolder"] == "unet"
        assert unet_spec["revision"] is None

        _library, _cls, vae_spec = index["vae"]
        assert vae_spec["pretrained_model_name_or_path"] == "hf-internal-testing/tiny-stable-diffusion-xl-pipe"

        loaded_pipe = ModularPipeline.from_pretrained(save_dir)
        loaded_pipe.load_components(names=["unet"], dtype=torch.float32, local_files_only=True)
        assert loaded_pipe.unet is not None

    def test_save_pretrained_overwrite_modular_index(self, tmp_path):
        """With overwrite_modular_index=True, all component references should point to the save directory."""
        pipe = ModularPipeline.from_pretrained("hf-internal-testing/tiny-stable-diffusion-xl-pipe")
        pipe.load_components(dtype=torch.float32)

        save_dir = str(tmp_path / "my-pipeline")
        pipe.save_pretrained(save_dir, overwrite_modular_index=True)

        with open(os.path.join(save_dir, "modular_model_index.json")) as f:
            index = json.load(f)

        for component_name in ["unet", "vae", "text_encoder", "text_encoder_2"]:
            if component_name not in index:
                continue
            _library, _cls, spec = index[component_name]
            assert spec["pretrained_model_name_or_path"] == save_dir, (
                f"{component_name} should point to save dir but got {spec['pretrained_model_name_or_path']}"
            )
            assert spec["subfolder"] == component_name

        loaded_pipe = ModularPipeline.from_pretrained(save_dir)
        loaded_pipe.load_components(dtype=torch.float32)

        assert loaded_pipe.unet is not None
        assert loaded_pipe.vae is not None


CUSTOM_BLOCKS_CODE = """
from diffusers.modular_pipelines import InputParam, ModularPipelineBlocks, OutputParam, SequentialPipelineBlocks


class DummyTextEncoderStep(ModularPipelineBlocks):
    @property
    def inputs(self):
        return [InputParam("prompt", type_hint=str, required=True)]

    @property
    def intermediate_outputs(self):
        return [OutputParam("prompt_embeds", type_hint=str)]

    def __call__(self, components, state):
        block_state = self.get_block_state(state)
        block_state.prompt_embeds = block_state.prompt
        self.set_block_state(state, block_state)
        return components, state


class DummyDecodeStep(ModularPipelineBlocks):
    @property
    def inputs(self):
        return [InputParam("prompt_embeds", type_hint=str, required=True)]

    @property
    def intermediate_outputs(self):
        return [OutputParam("images", type_hint=str)]

    def __call__(self, components, state):
        block_state = self.get_block_state(state)
        block_state.images = block_state.prompt_embeds
        self.set_block_state(state, block_state)
        return components, state


class DummyCustomBlocks(SequentialPipelineBlocks):
    block_classes = [DummyTextEncoderStep, DummyDecodeStep]
    block_names = ["text_encoder", "decode"]
"""


class TestModularPipelineStageAndWorkflow:
    """Test that a pipeline created with `stage` or `workflow` can be saved and loaded again."""

    repo = "hf-internal-testing/tiny-stable-diffusion-xl-pipe"

    def test_save_load_stage(self, tmp_path):
        pipe = ModularPipeline.from_pretrained(self.repo)

        for stage, sub_block in pipe.blocks.sub_blocks.items():
            stage_pipe = ModularPipeline.from_pretrained(self.repo, stage=stage)
            assert stage_pipe.blocks.__class__ is sub_block.__class__
            assert stage_pipe.config["_blocks_class_name"] == "StableDiffusionXLAutoBlocks"
            assert stage_pipe.config["_stage"] == stage

            save_dir = str(tmp_path / stage)
            stage_pipe.save_pretrained(save_dir)
            loaded_pipe = ModularPipeline.from_pretrained(save_dir)

            assert loaded_pipe.__class__ is stage_pipe.__class__
            assert loaded_pipe.blocks.__class__ is sub_block.__class__
            assert loaded_pipe.component_names == stage_pipe.component_names

    def test_save_load_workflow(self, tmp_path):
        workflow_pipe = ModularPipeline.from_pretrained(self.repo, workflow="text2image")
        assert workflow_pipe.config["_blocks_class_name"] == "StableDiffusionXLAutoBlocks"
        assert workflow_pipe.config["_workflow"] == "text2image"

        save_dir = str(tmp_path / "pipeline")
        workflow_pipe.save_pretrained(save_dir)
        loaded_pipe = ModularPipeline.from_pretrained(save_dir)

        assert list(loaded_pipe.blocks.sub_blocks) == list(workflow_pipe.blocks.sub_blocks)
        assert loaded_pipe.component_names == workflow_pipe.component_names

    def test_load_saved_stage_as_another_stage_or_workflow_raises(self, tmp_path):
        save_dir = str(tmp_path / "decode")
        ModularPipeline.from_pretrained(self.repo, stage="decode").save_pretrained(save_dir)

        with pytest.raises(
            ValueError, match="saved for stage 'decode'. It cannot be loaded with stage='text_encoder'"
        ):
            ModularPipeline.from_pretrained(save_dir, stage="text_encoder")
        with pytest.raises(ValueError, match="`stage` and `workflow` cannot be used together"):
            ModularPipeline.from_pretrained(save_dir, workflow="text2image")

        # passing the saved stage is allowed
        loaded_pipe = ModularPipeline.from_pretrained(save_dir, stage="decode")
        assert loaded_pipe.config["_stage"] == "decode"

    def test_load_saved_workflow_as_another_workflow_or_stage_raises(self, tmp_path):
        save_dir = str(tmp_path / "text2image")
        ModularPipeline.from_pretrained(self.repo, workflow="text2image").save_pretrained(save_dir)

        with pytest.raises(ValueError, match="saved for workflow 'text2image'. It cannot be loaded with workflow="):
            ModularPipeline.from_pretrained(save_dir, workflow="image2image")
        with pytest.raises(ValueError, match="`stage` and `workflow` cannot be used together"):
            ModularPipeline.from_pretrained(save_dir, stage="decode")

        loaded_pipe = ModularPipeline.from_pretrained(save_dir, workflow="text2image")
        assert loaded_pipe.config["_workflow"] == "text2image"

    def test_save_load_stage_custom_blocks(self, tmp_path):
        # custom blocks are loaded from the code in the repo, not rebuilt from `_blocks_class_name`
        repo = str(tmp_path / "repo")
        os.makedirs(repo)
        with open(os.path.join(repo, "block.py"), "w") as f:
            f.write(CUSTOM_BLOCKS_CODE)
        with open(os.path.join(repo, "modular_config.json"), "w") as f:
            json.dump({"auto_map": {"ModularPipelineBlocks": "block.DummyCustomBlocks"}}, f)
        with open(os.path.join(repo, "modular_model_index.json"), "w") as f:
            json.dump({"_class_name": "ModularPipeline", "_blocks_class_name": "DummyCustomBlocks"}, f)

        stage_pipe = ModularPipeline.from_pretrained(repo, trust_remote_code=True, stage="decode")
        assert stage_pipe.blocks.__class__.__name__ == "DummyDecodeStep"
        assert stage_pipe.config["_blocks_class_name"] == "DummyCustomBlocks"

        # `save_pretrained` does not save the code of the blocks, so we copy it
        save_dir = str(tmp_path / "decode")
        stage_pipe.save_pretrained(save_dir)
        for filename in ["block.py", "modular_config.json"]:
            shutil.copy(os.path.join(repo, filename), save_dir)

        loaded_pipe = ModularPipeline.from_pretrained(save_dir, trust_remote_code=True)
        assert loaded_pipe.blocks.__class__.__name__ == "DummyDecodeStep"
        assert loaded_pipe.config["_stage"] == "decode"

        with pytest.raises(
            ValueError, match="saved for stage 'decode'. It cannot be loaded with stage='text_encoder'"
        ):
            ModularPipeline.from_pretrained(save_dir, trust_remote_code=True, stage="text_encoder")

    def test_stage_not_found_raises(self):
        with pytest.raises(ValueError, match="Stage 'not_a_stage' not found"):
            ModularPipeline.from_pretrained(self.repo, stage="not_a_stage")

    def test_stage_and_workflow_raises(self):
        with pytest.raises(ValueError, match="`stage` and `workflow` cannot be used together"):
            ModularPipeline.from_pretrained(self.repo, stage="decode", workflow="text2image")


class TestModularPipelineInitFallback:
    """Test that ModularPipeline.__init__ falls back to default_blocks_name when
    _blocks_class_name is a base class (e.g. SequentialPipelineBlocks saved by from_blocks_dict)."""

    def test_init_fallback_when_blocks_class_name_is_base_class(self, tmp_path):
        # 1. Load pipeline and get a workflow (returns a base SequentialPipelineBlocks)
        pipe = ModularPipeline.from_pretrained("hf-internal-testing/tiny-stable-diffusion-xl-pipe")
        assert pipe.__class__.__name__ == "StableDiffusionXLModularPipeline"
        assert pipe.blocks.__class__.__name__ == "StableDiffusionXLAutoBlocks"

        t2i_blocks = pipe.blocks.get_workflow("text2image")
        assert t2i_blocks.__class__.__name__ == "SequentialPipelineBlocks"

        # 2. Use init_pipeline to create a new pipeline from the workflow blocks
        t2i_pipe = t2i_blocks.init_pipeline("hf-internal-testing/tiny-stable-diffusion-xl-pipe")

        # 3. Save and reload — the saved config will have _blocks_class_name="SequentialPipelineBlocks".
        # Saving warns that the blocks cannot be rebuilt, loading raises a deprecation warning.
        save_dir = str(tmp_path / "pipeline")
        logger = logging.get_logger("diffusers.modular_pipelines.modular_pipeline")
        with CaptureLogger(logger) as cap_logger:
            t2i_pipe.save_pretrained(save_dir)
        assert "assembled at runtime" in cap_logger.out

        with pytest.warns(FutureWarning, match="set `_blocks_class_name` .* to `StableDiffusionXLAutoBlocks`"):
            loaded_pipe = ModularPipeline.from_pretrained(save_dir)

        # 4. Verify it fell back to default_blocks_name and has correct blocks
        assert loaded_pipe.__class__.__name__ == pipe.__class__.__name__
        assert loaded_pipe._blocks.__class__.__name__ == pipe._blocks.__class__.__name__
        assert len(loaded_pipe._blocks.sub_blocks) == len(pipe._blocks.sub_blocks)

    def test_init_raises_without_resolvable_blocks(self):
        # The base class has no `default_blocks_name`, so with no `blocks` there is nothing to build from.
        with pytest.raises(ValueError, match="No pipeline blocks could be resolved"):
            ModularPipeline()


class TestLoadFromLocalCopy:
    def test_local_copy_loads_present_components_locally(self, tmp_path):
        """`hf download --local-dir` keeps the index pointing at the Hub; components whose subfolder is present in
        the local copy load from it, the rest keep their recorded spec."""
        local_dir = str(tmp_path / "local-copy")
        cache_dir = str(tmp_path / "cache")
        snapshot_download("hf-internal-testing/tiny-anima-modular-pipe", local_dir=local_dir)

        pipe = ModularPipeline.from_pretrained(local_dir)
        for name in ("vae", "transformer", "text_encoder", "scheduler"):
            spec = pipe._component_specs[name]
            assert spec.pretrained_model_name_or_path == local_dir, f"{name} should load from the local copy"
            assert spec.revision is None
        assert (
            pipe._component_specs["t5_tokenizer"].pretrained_model_name_or_path == "hf-internal-testing/tiny-random-t5"
        )

        pipe.load_components(names=["vae"], dtype=torch.float32, local_files_only=True, cache_dir=cache_dir)
        assert pipe.vae is not None
        cached_weights = [p for p in (tmp_path / "cache").rglob("*") if p.suffix in (".safetensors", ".bin")]
        assert cached_weights == [], f"weights should not be in the Hub cache: {cached_weights}"

    def test_local_copy_missing_files_keeps_recorded_spec(self, tmp_path):
        """A missing subfolder, or a model subfolder without weight files (e.g. a partial download), keeps the
        recorded spec instead of shadowing it with an unloadable folder."""
        local_dir = str(tmp_path / "local-copy")
        snapshot_download("hf-internal-testing/tiny-anima-modular-pipe", local_dir=local_dir)
        shutil.rmtree(os.path.join(local_dir, "transformer"))
        for filename in os.listdir(os.path.join(local_dir, "vae")):
            if filename.endswith((".safetensors", ".bin")):
                os.remove(os.path.join(local_dir, "vae", filename))

        pipe = ModularPipeline.from_pretrained(local_dir)
        assert (
            pipe._component_specs["transformer"].pretrained_model_name_or_path
            == "hf-internal-testing/tiny-anima-modular-pipe"
        )
        assert (
            pipe._component_specs["vae"].pretrained_model_name_or_path == "hf-internal-testing/tiny-anima-modular-pipe"
        )
        assert pipe._component_specs["text_encoder"].pretrained_model_name_or_path == local_dir

    def test_local_copy_loads_components_at_root(self, tmp_path):
        """A component recorded without a subfolder is at the root of its repo; when the local copy has its files
        there it is loaded from the copy: weights for a model, the saved config file for anything else."""
        local_dir = str(tmp_path / "local-copy")
        snapshot_download("hf-internal-testing/tiny-cosmos3-modular-pipe", local_dir=local_dir)
        index_path = os.path.join(local_dir, "modular_model_index.json")
        with open(index_path) as f:
            index = json.load(f)
        root_components = ["transformer", "scheduler", "text_tokenizer"]
        for name in root_components:
            for filename in os.listdir(os.path.join(local_dir, name)):
                shutil.move(os.path.join(local_dir, name, filename), os.path.join(local_dir, filename))
            index[name][2]["subfolder"] = None
        with open(index_path, "w") as f:
            json.dump(index, f)

        pipe = ModularPipeline.from_pretrained(local_dir)
        for name in root_components:
            assert pipe._component_specs[name].pretrained_model_name_or_path == local_dir, f"{name} not local"
        pipe.load_components(names=root_components, dtype=torch.float32, local_files_only=True)
        for name in root_components:
            assert getattr(pipe, name) is not None, f"{name} did not load from the local copy"
