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

import gc
from typing import Callable

import pytest
import torch

import diffusers
from diffusers import ModularPipeline, ModularPipelineBlocks
from diffusers.modular_pipelines import insert_step_callback
from diffusers.utils import logging

from ...pipelines.testing_utils.common import cast_pipeline_to_dtype
from ...testing_utils import (
    CaptureLogger,
    backend_empty_cache,
    require_accelerator,
    torch_device,
)


class BaseModularPipelineTesterConfig:
    """
    Base class defining the configuration interface for modular pipeline testing.

    A concrete config must set `pipeline_blocks_class` and `pretrained_model_name_or_path` and implement
    `get_dummy_inputs()`; `params` and `batch_params` declare which inputs the blocks are expected to accept and which
    of them are batched. This class only declares the testing contract; the pipeline builder and the cached reference
    output live on `BaseModularPipelineOutputMixin` (mirroring the non-modular `BasePipelineTesterConfig`).
    """

    # Canonical parameters that are passed to `__call__` regardless of the type of pipeline. They are always
    # optional and have common sense default values.
    optional_params = frozenset(["num_inference_steps", "num_images_per_prompt", "latents", "output_type"])
    # Parameters the pipeline deliberately does NOT accept — e.g. `negative_prompt` on a
    # guidance-distilled pipeline. `test_pipeline_call_signature` asserts they are absent,
    # so accidentally (re)introducing one fails the test.
    not_params = frozenset()
    # this is modular specific: generator needs to be a intermediate input because it's mutable
    intermediate_params = frozenset(["generator"])
    # Output type for the pipeline (e.g., "images" for image pipelines, "videos" for video pipelines)
    # Subclasses can override this to change the expected output type
    output_name = "images"
    # State name of the latents the denoise group hands to the decoder. Chunked families that hand over a list of
    # per-chunk latents (e.g. `latent_chunks`) are checked chunk by chunk. A family that leaves no latents in the
    # state, or not yet in its canonical form, skips `test_latents_output_in_canonical_form` with a reason.
    latents_output_name = "latents"

    @property
    def expected_latents_shape(self) -> tuple:
        raise NotImplementedError(
            "You need to set the attribute `expected_latents_shape` in the child test class: the one canonical form "
            "this family keeps latents in after the denoise group, for the geometry `get_dummy_inputs()` produces. "
            "That is the form the VAE encoder blocks produce and the decoder step takes: the plain grid (e.g. "
            "`(1, 4, 32, 32)`) for most families, or the patchified grid for families whose VAE statistics are "
            "defined over patchified channels (e.g. `AutoencoderKLFlux2`)."
        )

    # ==================== Required interface ====================

    @property
    def pipeline_class(self) -> Callable | ModularPipeline:
        raise NotImplementedError(
            "You need to set the attribute `pipeline_class = ClassNameOfPipeline` in the child test class. "
            "See existing pipeline tests for reference."
        )

    @property
    def pretrained_model_name_or_path(self) -> str:
        raise NotImplementedError(
            "You need to set the attribute `pretrained_model_name_or_path` in the child test class. See existing pipeline tests for reference."
        )

    @property
    def pipeline_blocks_class(self) -> Callable | ModularPipelineBlocks:
        raise NotImplementedError(
            "You need to set the attribute `pipeline_blocks_class = ClassNameOfPipelineBlocks` in the child test class. "
            "See existing pipeline tests for reference."
        )

    def get_dummy_inputs(self, seed=0):
        raise NotImplementedError(
            "You need to implement `get_dummy_inputs(self, device, seed)` in the child test class. "
            "See existing pipeline tests for reference."
        )

    @property
    def params(self) -> frozenset:
        raise NotImplementedError(
            "You need to set the attribute `params` in the child test class. "
            "`params` are checked for if all values are present in `__call__`'s signature."
            " You can set `params` using one of the common set of parameters defined in `pipeline_params.py`"
            " e.g., `TEXT_TO_IMAGE_PARAMS` defines the common parameters used in text to  "
            "image pipelines, including prompts and prompt embedding overrides."
            "If your pipeline's set of arguments has minor changes from one of the common sets of arguments, "
            "do not make modifications to the existing common sets of arguments. I.e. a text to image pipeline "
            "with non-configurable height and width arguments should set the attribute as "
            "`params = TEXT_TO_IMAGE_PARAMS - {'height', 'width'}`. "
            "See existing pipeline tests for reference."
        )

    @property
    def batch_params(self) -> frozenset:
        raise NotImplementedError(
            "You need to set the attribute `batch_params` in the child test class. "
            "`batch_params` are the parameters required to be batched when passed to the pipeline's "
            "`__call__` method. `pipeline_params.py` provides some common sets of parameters such as "
            "`TEXT_TO_IMAGE_BATCH_PARAMS`, `IMAGE_VARIATION_BATCH_PARAMS`, etc... If your pipeline's "
            "set of batch arguments has minor changes from one of the common sets of batch arguments, "
            "do not make modifications to the existing common sets of batch arguments. I.e. a text to "
            "image pipeline `negative_prompt` is not batched should set the attribute as "
            "`batch_params = TEXT_TO_IMAGE_BATCH_PARAMS - {'negative_prompt'}`. "
            "See existing pipeline tests for reference."
        )

    @property
    def expected_workflow_blocks(self) -> dict:
        raise NotImplementedError(
            "You need to set the attribute `expected_workflow_blocks` in the child test class. "
            "`expected_workflow_blocks` is a dictionary that maps workflow names to list of block names. "
            "See existing pipeline tests for reference."
        )

    # ==================== Shared helpers ====================

    def get_generator(self, seed=0):
        # Always build the generator on CPU: a CPU generator works with a pipeline placed on any device (the tensor
        # is created on CPU and moved), whereas an accelerator generator cannot seed a CPU tensor, which the tests
        # that run the pipeline on CPU rely on.
        return torch.Generator("cpu").manual_seed(seed)

    # ==================== Fixtures ====================

    @pytest.fixture(autouse=True)
    def cleanup(self):
        """Free VRAM before/after each test (replaces unittest setUp/tearDown)."""
        torch.compiler.reset()
        gc.collect()
        backend_empty_cache(torch_device)
        yield
        torch.compiler.reset()
        gc.collect()
        backend_empty_cache(torch_device)


class BaseModularPipelineOutputMixin:
    """Provides the `get_pipeline` builder and the class-scoped `base_pipe_output` fixture shared across tester
    mixins.

    Kept separate from `BaseModularPipelineTesterConfig` — which only declares the testing contract and performs no
    computation — so any mixin that needs to build a pipeline or read the cached reference output
    (`ModularPipelineTesterMixin`, the loading and memory mixins, ...) can inherit it without duplicating the
    build-and-forward.
    """

    def get_pipeline(self, components_manager=None, dtype=torch.float32):
        """Build the pipeline under test from `pipeline_blocks_class` and load its components.

        The pipeline is left wherever `load_components` put it — callers that need it elsewhere should chain
        `.to(torch_device)`.
        """
        pipeline = self.pipeline_blocks_class().init_pipeline(
            self.pretrained_model_name_or_path, components_manager=components_manager
        )
        pipeline.load_components(dtype=dtype)
        pipeline.set_progress_bar_config(disable=None)
        return pipeline

    def run_pipe(self, pipe, **extra_inputs):
        """Run the pipeline on the standard dummy inputs (fresh seeded generator) and return its output.

        `base_pipe_output` is produced by this same helper, so outputs are directly comparable against it. Pass
        `extra_inputs` to override individual dummy inputs. Similar to the non-modular `BasePipelineOutputMixin.run_pipe`,
        which is what lets the pipeline-level tester mixins (the LoRA ones, in particular) run unchanged here.
        """
        inputs = self.get_dummy_inputs()
        inputs.update(extra_inputs)
        return pipe(**inputs, output=self.output_name)

    @pytest.fixture(scope="class")
    def base_pipe_output(self):
        """Output of a freshly built pipeline on the standard dummy inputs, computed once per test class."""
        return self.run_pipe(self.get_pipeline().to(torch_device))


class ModularPipelineTesterMixin(BaseModularPipelineOutputMixin):
    """
    Common inference tests for each modular pipeline: call signature, batching, dtype/device handling and NaN-free
    outputs.

    Designed to be composed with `BaseModularPipelineTesterConfig` (which provides `pipeline_blocks_class`,
    `pretrained_model_name_or_path`, `get_dummy_inputs()` and the shared fixtures).
    """

    def test_pipeline_call_signature(self):
        pipe = self.get_pipeline()
        input_parameters = pipe.blocks.input_names
        optional_parameters = pipe.default_call_parameters

        def _check_for_parameters(parameters, expected_parameters, param_type):
            remaining_parameters = {param for param in parameters if param not in expected_parameters}
            assert len(remaining_parameters) == 0, (
                f"Required {param_type} parameters not present: {remaining_parameters}"
            )

        _check_for_parameters(self.params, input_parameters, "input")
        _check_for_parameters(self.optional_params, optional_parameters, "optional")

        unsupported_parameters = {param for param in self.not_params if param in input_parameters}
        assert len(unsupported_parameters) == 0, (
            f"Parameters declared in `not_params` unexpectedly present in the pipeline inputs: {unsupported_parameters}"
        )

    def test_no_input_is_both_required_and_has_a_default(self):
        # `InputParam` warns and drops `required` when a declaration is both required and has a default (see the
        # pitfalls list in `.ai/references/modular.md`). Building the blocks and reading their `inputs` constructs
        # every `InputParam` of every sub-block, so a clean log means no block in this pipeline declares one
        logger = logging.get_logger("diffusers.modular_pipelines.modular_pipeline_utils")
        with CaptureLogger(logger) as cap_logger:
            blocks = self.pipeline_blocks_class()
            blocks.inputs
        assert "is required and declares a default" not in cap_logger.out, cap_logger.out

    def test_inference_batch_consistent(self, batch_sizes=[2], batch_generator=True):
        """A batched call runs and returns one output per prompt.

        This test repeats every input of the dummy inputs that is listed in `batch_params` to build a batched call,
        and checks that the call returns the correct number of outputs, e.g. with
        `batch_params = frozenset(["prompt", "image"])`:
            pipe(prompt=p, image=i)    ->    pipe(prompt=[p, p], image=[i, i])    returns 2 outputs
        Some inputs take a list of values for one prompt, e.g. the reference images of an editing pipeline. Their
        `InputParam` is declared with `condition_multiple=True`, and they are repeated as a list of lists:
            pipe(prompt=p, image=i)    ->    pipe(prompt=[p, p], image=[[i], [i]])

        Set `batch_params` on the test class to the inputs that can be passed one per prompt: `prompt`, and any
        other condition (`negative_prompt`, `image`, `mask_image`, ...) that accepts a list with one entry per
        prompt. Leave an input out when the pipeline does not accept one value per prompt for it. A pipeline that
        takes one prompt per call has an empty `batch_params`, and should skip this test.
        """
        pipe = self.get_pipeline().to(torch_device)

        inputs = self.get_dummy_inputs()
        inputs["generator"] = self.get_generator(0)

        logger = logging.get_logger(pipe.__module__)
        logger.setLevel(level=diffusers.logging.FATAL)

        # prepare batched inputs
        batched_inputs = []
        for batch_size in batch_sizes:
            batched_input = {}
            batched_input.update(inputs)

            for name in self.batch_params:
                if name not in inputs:
                    continue

                value = inputs[name]
                # an input that takes a list of values per prompt (`condition_multiple`) is batched as a list of lists
                declared = {param.name: param for param in pipe.blocks.inputs}.get(name)
                if declared is not None and declared.condition_multiple and not isinstance(value, list):
                    value = [value]
                batched_input[name] = batch_size * [value]

            if batch_generator and "generator" in inputs:
                batched_input["generator"] = [self.get_generator(i) for i in range(batch_size)]

            if "batch_size" in inputs:
                batched_input["batch_size"] = batch_size

            batched_inputs.append(batched_input)

        logger.setLevel(level=diffusers.logging.WARNING)
        for batch_size, batched_input in zip(batch_sizes, batched_inputs):
            output = pipe(**batched_input, output=self.output_name)
            assert len(output) == batch_size, "Output is different from expected batch size"

    def test_inference_batch_single_identical(
        self,
        batch_size=2,
        expected_max_diff=1e-4,
    ):
        """The first output of a batched call is the same as the output of the single call.

        The batch is built like in `test_inference_batch_consistent`, from the inputs listed in `batch_params`:
            pipe(prompt=p, image=i)              returns 1 output
            pipe(prompt=[p, p], image=[i, i])    returns 2 outputs, the first one equal to the output above
        Every row of the batch gets its own generator, and the first row uses the seed of the single call.

        Every prompt gets the same values, so this does not check that each prompt is paired with its own value. See
        `test_condition_batch_mapping` for that.
        """
        pipe = self.get_pipeline().to(torch_device)
        inputs = self.get_dummy_inputs()

        # Reset generator in case it is has been used in self.get_dummy_inputs
        inputs["generator"] = self.get_generator(0)

        logger = logging.get_logger(pipe.__module__)
        logger.setLevel(level=diffusers.logging.FATAL)

        # batchify inputs
        batched_inputs = {}
        batched_inputs.update(inputs)

        for name in self.batch_params:
            if name not in inputs:
                continue

            value = inputs[name]
            # an input that takes a list of values per prompt (`condition_multiple`) is batched as a list of lists
            declared = {param.name: param for param in pipe.blocks.inputs}.get(name)
            if declared is not None and declared.condition_multiple and not isinstance(value, list):
                value = [value]
            batched_inputs[name] = batch_size * [value]

        if "generator" in inputs:
            batched_inputs["generator"] = [self.get_generator(i) for i in range(batch_size)]

        if "batch_size" in inputs:
            batched_inputs["batch_size"] = batch_size

        output = pipe(**inputs, output=self.output_name)
        output_batch = pipe(**batched_inputs, output=self.output_name)

        assert output_batch.shape[0] == batch_size

        # For batch comparison, we only need to compare the first item
        if output_batch.shape[0] == batch_size and output.shape[0] == 1:
            output_batch = output_batch[0:1]

        max_diff = torch.abs(output_batch - output).max()
        assert max_diff < expected_max_diff, "Batch inference results different from single inference results"

    @pytest.mark.skipif(torch_device not in ["cuda", "xpu"], reason="half-precision inference requires CUDA or XPU")
    @require_accelerator
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
    def test_half_precision_inference_no_nan(self, dtype):
        # Models are usually run in half precision (fp16/bf16), so rather than comparing against an fp32 reference
        # (which carries little signal) we just run half-precision inference and check the output has no NaNs.
        pipe = cast_pipeline_to_dtype(self.get_pipeline().to(torch_device), dtype)

        inputs = self.get_dummy_inputs()
        if "generator" in inputs:
            inputs["generator"] = self.get_generator(0)
        output = pipe(**inputs, output=self.output_name)

        assert not torch.isnan(output).any(), (
            f"`{self.pipeline_class.__name__}` produced NaNs during {dtype} inference."
        )

    @require_accelerator
    def test_to_device(self):
        pipe = self.get_pipeline().to("cpu")

        model_devices = [
            component.device.type for component in pipe.components.values() if getattr(component, "device", None)
        ]
        assert all(device == "cpu" for device in model_devices), "All pipeline components are not on CPU"

        pipe.to(torch_device)
        model_devices = [
            component.device.type for component in pipe.components.values() if getattr(component, "device", None)
        ]
        assert all(device == torch_device for device in model_devices), (
            "All pipeline components are not on accelerator device"
        )

    def test_inference_is_not_nan_cpu(self):
        pipe = self.get_pipeline().to("cpu")

        inputs = self.get_dummy_inputs()
        output = pipe(**inputs, output=self.output_name)
        assert torch.isnan(output).sum() == 0, "CPU Inference returns NaN"

    @require_accelerator
    def test_inference_is_not_nan(self, base_pipe_output):
        assert torch.isnan(base_pipe_output).sum() == 0, "Accelerator Inference returns NaN"

    def test_step_callback(self, base_pipe_output):
        pipe = self.get_pipeline().to(torch_device)
        insert_step_callback(pipe)

        calls = []

        def callback(pipeline, step, timestep, callback_kwargs):
            calls.append((step, callback_kwargs["num_timesteps"], "latents" in callback_kwargs))
            return callback_kwargs

        output = self.run_pipe(pipe, callback_on_step_end=callback)

        assert len(calls) > 0, "The callback was never called"
        num_timesteps = calls[0][1]
        assert [step for step, _, _ in calls] == list(range(num_timesteps))
        assert all(has_latents for _, _, has_latents in calls)
        assert torch.abs(base_pipe_output - output).max() < 1e-3, "The callback changed the output"

    def test_step_callback_early_stop(self, base_pipe_output):
        pipe = self.get_pipeline().to(torch_device)
        insert_step_callback(pipe)

        class StopGeneration(BaseException):
            pass

        steps = []

        def callback(pipeline, step, timestep, callback_kwargs):
            steps.append(step)
            raise StopGeneration

        with pytest.raises(StopGeneration):
            self.run_pipe(pipe, callback_on_step_end=callback)
        assert steps == [0], "The run did not stop at the first step"

        # the pipeline stays usable after a stopped run
        output = self.run_pipe(pipe)
        assert torch.abs(base_pipe_output - output).max() < 1e-3

    def test_num_images_per_prompt(self, batch_sizes=[1, 2], num_images_per_prompts=[1, 2]):
        pipe = self.get_pipeline().to(torch_device)

        if "num_images_per_prompt" not in pipe.blocks.input_names:
            pytest.skip("Skipping test as `num_images_per_prompt` is not present in input names.")

        for batch_size in batch_sizes:
            for num_images_per_prompt in num_images_per_prompts:
                inputs = self.get_dummy_inputs()

                for key in inputs.keys():
                    if key in self.batch_params:
                        value = inputs[key]
                        # an input that takes a list of values per prompt (`condition_multiple`) is batched as a list of lists
                        declared = {param.name: param for param in pipe.blocks.inputs}.get(key)
                        if declared is not None and declared.condition_multiple and not isinstance(value, list):
                            value = [value]
                        inputs[key] = batch_size * [value]

                images = pipe(**inputs, num_images_per_prompt=num_images_per_prompt, output=self.output_name)

                assert images.shape[0] == batch_size * num_images_per_prompt

    def test_condition_batch_mapping(self, expected_max_diff=1e-4, num_per_prompts=[1, 2]):
        """Every prompt of a batch is paired with the correct value of a declared condition, also with several images
        per prompt (e.g. `num_images_per_prompt`/`num_videos_per_prompt`).

        `test_inference_batch_single_identical` gives every prompt the same value, so it passes even when the values
        go to the wrong prompts. This test uses 2 different prompts and 2 different values to catch mistakes such as:
            - with `num_images_per_prompt=2`, the prompts are repeated as [p0, p0, p1, p1] but the values as
              [i0, i1, i0, i1]

        The test runs on every input of the dummy inputs that declares a `condition_type` other than text and is
        listed in `batch_params` (see `test_inference_batch_consistent`), e.g. the `image` of an image-to-image
        pipeline. With 2 prompts p0 and p1, and 2 images i0 and i1, the call that is tested is:
            pipe(prompt=[p0, p1], image=[i0, i1])
        Its first output should be made from (p0, i0) and its second output from (p1, i1).

        To check that, the test makes 4 more calls with the same generator, so that an output always gets the same
        noise as the output at the same position of the tested call. Two calls give the expected outputs:
            pipe(prompt=[p0, p0], image=[i0, i0])    its first output is made from (p0, i0)
            pipe(prompt=[p1, p1], image=[i1, i1])    its second output is made from (p1, i1)
        The first output of the tested call must be equal to the first output of the first one, and its second
        output to the second output of the second one.

        The test also checks that the outputs of the tested call are different from the outputs of these two calls:
            pipe(prompt=[p0, p1], image=[i1, i0])    the images are swapped
            pipe(prompt=[p1, p0], image=[i0, i1])    the prompts are swapped

        For an input declared with `condition_multiple=True`, e.g. the reference images of an editing pipeline, i0
        and i1 are lists: `image=[[i0], [i1]]`.

        i0 and i1 are the dummy value of the input from `get_dummy_inputs(seed=0)` and `get_dummy_inputs(seed=1)`,
        so the dummy inputs must build it from the seed. p0 is the dummy prompt and p1 is a fixed second prompt.

        The whole check is repeated for every value of `num_per_prompts`, passed as `num_images_per_prompt` or
        `num_videos_per_prompt`, whichever the pipeline has.
        """
        pipe = self.get_pipeline().to(torch_device)
        if "prompt" not in self.batch_params:
            pytest.skip("The pipeline takes one prompt per call.")

        # The conditions to test, e.g. ["image"]: the inputs of the dummy inputs that declare a `condition_type` other
        # than text and can be passed one per prompt.
        dummy_inputs = self.get_dummy_inputs()
        conditions = [
            param.name
            for param in pipe.blocks.inputs
            if param.condition_type not in (None, "text")
            and dummy_inputs.get(param.name) is not None
            and param.name in self.batch_params
        ]
        if not conditions:
            pytest.skip("The dummy inputs have no input in `batch_params` that declares a `condition_type`.")

        # The 2 prompts: p0 is the dummy prompt, p1 is a different one.
        num_prompts = 2
        prompts = [dummy_inputs["prompt"], "A photo of a red car parked on a street"]

        # The name of the input for N outputs per prompt. Without one, only N=1 is tested.
        if "num_images_per_prompt" in pipe.blocks.input_names:
            num_per_prompt_name = "num_images_per_prompt"
        elif "num_videos_per_prompt" in pipe.blocks.input_names:
            num_per_prompt_name = "num_videos_per_prompt"
        else:
            num_per_prompt_name = None
            num_per_prompts = [1]

        for name in conditions:
            # The 2 items, one for each prompt: the dummy value of the input for seed 0 and for seed 1. One item is
            # what one prompt gets, so it depends on the declaration of the input, e.g.
            #   InputParam("image", condition_type="image")                             items = [i0, i1]
            #   InputParam("image", condition_type="image", condition_multiple=True)    items = [[i0], [i1]]
            declared = {param.name: param for param in pipe.blocks.inputs}[name]
            items = []
            for seed in (0, 1):
                value = self.get_dummy_inputs(seed=seed)[name]
                if declared.condition_multiple and not isinstance(value, list):
                    value = [value]
                items.append(value)

            for num_per_prompt in num_per_prompts:
                # The 5 calls of the docstring. Each call is written as the (prompt, item) of its 2 prompts, e.g.
                # [(0, 0), (1, 1)] is pipe(prompt=[p0, p1], image=[i0, i1]).
                outputs = []
                for pairs in (
                    [(0, 0), (1, 1)],  # the tested call
                    [(0, 0), (0, 0)],  # expected first output
                    [(1, 1), (1, 1)],  # expected second output
                    [(0, 1), (1, 0)],  # the items are swapped
                    [(1, 0), (0, 1)],  # the prompts are swapped
                ):
                    inputs = self.get_dummy_inputs()
                    # the same seed for every call, so that an output gets the same noise in all of them
                    inputs["generator"] = self.get_generator(0)
                    # any other batched input (e.g. `negative_prompt`) is repeated for the 2 prompts
                    for key in self.batch_params:
                        if key in inputs and key not in conditions:
                            inputs[key] = num_prompts * [inputs[key]]
                    inputs["prompt"] = [prompts[prompt_idx] for prompt_idx, _ in pairs]
                    inputs[name] = [items[item_idx] for _, item_idx in pairs]
                    if num_per_prompt > 1:
                        inputs[num_per_prompt_name] = num_per_prompt
                    outputs.append(pipe(**inputs, output=self.output_name))
                tested, expected, other_item, other_prompt = outputs[0], outputs[1:3], outputs[3], outputs[4]

                assert tested.shape[0] == num_prompts * num_per_prompt
                for prompt_idx in range(num_prompts):
                    # the outputs of this prompt, e.g. with N=2: outputs 0-1 for p0 and outputs 2-3 for p1
                    rows = slice(prompt_idx * num_per_prompt, (prompt_idx + 1) * num_per_prompt)
                    case = f"`{name}`, prompt {prompt_idx}, {num_per_prompt} output(s) per prompt"

                    # equal to the call where every prompt is this prompt with its own item
                    diff = torch.abs(tested[rows] - expected[prompt_idx][rows]).max()
                    assert diff < expected_max_diff, (
                        f"{case}: the output is not made from the prompt and its own item (max diff {diff})."
                    )
                    # different from the calls with the other item or the other prompt
                    assert torch.abs(tested[rows] - other_item[rows]).max() > expected_max_diff, (
                        f"{case}: the two items give the same output, so the mapping cannot be checked. "
                        "`get_dummy_inputs(seed=0)` and `get_dummy_inputs(seed=1)` should return different values."
                    )
                    assert torch.abs(tested[rows] - other_prompt[rows]).max() > expected_max_diff, (
                        f"{case}: the two prompts give the same output, so the mapping cannot be checked."
                    )

    def test_condition_batch_forms(self):
        """A declared condition is accepted in every supported form, and rejected with a `ValueError` in any other.

        The test runs on every input of the dummy inputs that declares a `condition_type` other than text, e.g. the
        `image` of an image-to-image pipeline. It calls the pipeline with 1 prompt and with 2 prompts, and passes the
        condition in different forms. With two images a and b:

            1 prompt          input takes one image per prompt     input takes a list of images per prompt
                                                                    (declared with `condition_multiple=True`)
            a                 1 output                              1 output
            [a]               1 output                              1 output
            [a, b]            error: 2 images for 1 prompt          1 output, made from both images
            [[a], [b]]        error: not a list of images           error: 2 lists for 1 prompt

            2 prompts
            a                 2 outputs, a is used for both         2 outputs, a is used for both
            [a, b]            2 outputs, one image per prompt (*)   2 outputs, both images are used for both
            [a, b, a]         error: 3 images for 2 prompts         2 outputs, the 3 images are used for both
            [[a], [b]]        error: not a list of images           2 outputs, one list per prompt (*)
            [[a], [b], [a]]   error: not a list of images           error: 3 lists for 2 prompts

        (see `cases` below for the full list).

        (*) A pipeline can refuse one value per prompt for a condition, e.g. an editing pipeline that only takes one
        list of reference images for all prompts. Leave the input out of `batch_params` in that case: these forms
        must then raise a `ValueError` too.

        A call that is accepted must return one output per prompt; this test does not check which image is used for
        which prompt, see `test_condition_batch_mapping` for that.
        """
        pipe = self.get_pipeline().to(torch_device)
        if "prompt" not in self.batch_params:
            pytest.skip("The pipeline takes one prompt per call.")

        # The conditions to test, e.g. ["image"]: the inputs of the dummy inputs that declare a `condition_type` other
        # than text.
        dummy_inputs = self.get_dummy_inputs()
        conditions = [
            param.name
            for param in pipe.blocks.inputs
            if param.condition_type not in (None, "text") and dummy_inputs.get(param.name) is not None
        ]
        if not conditions:
            pytest.skip("The dummy inputs have no input that declares a `condition_type`.")

        for name in conditions:
            declared = {param.name: param for param in pipe.blocks.inputs}[name]
            # a and b: two single values (e.g. two images), the dummy value of the input for seed 0 and for seed 1
            a, b = [self.get_dummy_inputs(seed=seed)[name] for seed in (0, 1)]
            a = a[0] if isinstance(a, list) else a
            b = b[0] if isinstance(b, list) else b

            # The forms that pass one value per prompt return 2 outputs when the input is listed in `batch_params`,
            # and must raise otherwise.
            per_prompt = 2 if name in self.batch_params else None

            # Each case is (number of prompts, value, expected, expected with `condition_multiple`), where expected is
            # the number of outputs, or None when the call must raise a `ValueError`.
            cases = [
                # one prompt
                (1, a, 1, 1),
                (1, [a], 1, 1),
                (1, [a, b], None, 1),  # 2 items for 1 prompt / one list of 2
                (1, [[a, b]], None, 1),
                (1, [[a], [b]], None, None),  # 2 lists for 1 prompt
                # two prompts
                (2, a, 2, 2),  # shared
                (2, [a], 2, 2),  # shared
                (2, [a, b], per_prompt, 2),  # one per prompt / one list of 2 shared by both prompts
                (2, [a, b, a], None, 2),  # 3 items for 2 prompts / one list of 3 shared by both prompts
                (2, [[a, b]], None, 2),  # one list shared by both prompts
                (2, [[a], [b]], None, per_prompt),  # one list per prompt
                (2, [[a, b], [b, a]], None, per_prompt),  # one list per prompt
                (2, [[a], [b], [a]], None, None),  # 3 lists for 2 prompts
            ]
            for case_idx, (num_prompts, value, num_outputs, num_outputs_multiple) in enumerate(cases):
                expected = num_outputs_multiple if declared.condition_multiple else num_outputs
                inputs = self.get_dummy_inputs()
                # with 2 prompts, the prompt and any other batched input (e.g. `negative_prompt`) are repeated
                if num_prompts > 1:
                    for key in self.batch_params:
                        if key in inputs and key not in conditions:
                            inputs[key] = num_prompts * [inputs[key]]
                inputs[name] = value

                case = f"`{name}`, case {case_idx} ({num_prompts} prompt(s))"
                if expected is None:
                    with pytest.raises(ValueError):
                        pipe(**inputs, output=self.output_name)
                        pytest.fail(f"{case}: the call should raise a `ValueError`.")
                else:
                    output = pipe(**inputs, output=self.output_name)
                    assert output.shape[0] == expected, f"{case}: got {output.shape[0]} outputs, expected {expected}."

    def test_latents_output_in_canonical_form(self):
        # The denoise group must hand latents back in the family's one canonical form, so any block (a decoder, a
        # latent upsampler, a second denoise group) can consume them without geometry inputs. The decoder reads
        # the latents without removing them, so they are checked in the state after a full run.
        pipe = self.get_pipeline().to(torch_device)
        latents = pipe(**self.get_dummy_inputs(), output=self.latents_output_name)
        chunks = list(latents) if isinstance(latents, (list, tuple)) else [latents]
        shapes = sorted({tuple(chunk.shape) for chunk in chunks})

        assert shapes == [tuple(self.expected_latents_shape)], (
            f"Latents left in the state have shape {shapes}, expected the canonical "
            f"{tuple(self.expected_latents_shape)}"
        )
