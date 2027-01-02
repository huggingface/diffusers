# Copyright 2026 The HuggingFace Team. All rights reserved.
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

"""Build a Generative Media Spec (GMS) manifest from the declarations of modular pipeline blocks.

The manifest describes the model: its tasks, and the inputs, parameters and outputs of each. It is a starting point
that is pre-filled from what the blocks declare. Review it, and add what the blocks cannot tell (value ranges,
presets, descriptions) before publishing it as `gms.json`.
"""

import json
import os
import types
import typing
from typing import Any

from huggingface_hub import create_repo, upload_file


# diffusers workflow name (key) -> GMS well-known task name (value).
# A workflow that is not listed keeps its own name as a custom task.
WORKFLOW_TASKS = {
    "text2image": "text_to_image",
    "image2image": "image_to_image",
    "img2img": "image_to_image",
    "image_conditioned": "edit",
    "inpainting": "inpaint",
    "text2video": "text_to_video",
    "t2v": "text_to_video",
    "image2video": "image_to_video",
    "i2v": "image_to_video",
}
# GMS well-known task name (key) -> (its canonical input names, its canonical output name, its description).
# The inputs and the output are as the spec lists them: a workflow only takes a well-known name when its task has
# them. The description is the default one written to the manifest.
WELL_KNOWN_TASKS = {
    "text_to_image": (("prompt",), "image", "Text-to-image generation."),
    "image_to_image": (("prompt", "image"), "image", "Image-to-image generation."),
    "edit": (("prompt", "image"), "image", "Image editing, conditioned on one or more reference images."),
    "inpaint": (("prompt", "image", "mask"), "image", "Inpainting of the masked area of an image."),
    "text_to_video": (("prompt",), "video", "Text-to-video generation."),
    "image_to_video": (("prompt", "image"), "video", "Image-to-video generation."),
}
# Python type of a `type_hint` (key) -> GMS parameter type (value).
# In order of preference when a type hint allows several, so `int | float` is a number.
SCALAR_TYPES = {float: "number", int: "integer", bool: "boolean", str: "string"}
MANIFEST_FILENAME = "gms.json"


def derive_gms_manifest(blocks, model_id: str) -> dict[str, Any]:
    """
    Build a GMS manifest for `blocks`, with one task per workflow.

    Everything comes from what the blocks declare. The shared templates (`InputParam.template`,
    `OutputParam.template`) carry these declarations for the common inputs and outputs.

    - Input: an `InputParam` with a `condition_type`.
    - Parameter: any other `InputParam` that has a `"gms"` entry in its `metadata`. Its type comes from its
      `type_hint` and its default from its `default`.
    - Output: an `OutputParam` of the pipeline that has a `"gms"` entry in its `metadata`, with the output `type`.

    Descriptions are pre-filled: a well-known task gets a default one, and each input, parameter and output gets
    the `description` of its `InputParam` or `OutputParam`.

    The `"gms"` entry is a dict that is copied into the manifest entry, so it can also hold what only the model
    knows, e.g. `{"max": 100}` on a parameter or `{"multiple": {"max": 10}}` on an input. Two of its keys are read
    here: `name`, the public name when it differs from the argument name (`num_inference_steps` is `steps`), and
    `type`, for a parameter whose `type_hint` is not a GMS type (`generator` is the integer `seed`).

    Args:
        blocks (`ModularPipelineBlocks`): The blocks of the pipeline.
        model_id (`str`): The manifest `id`, conventionally `"publisher/name"`.

    Returns:
        `dict`: The manifest, ready to be written as `gms.json`.
    """

    def parameter_schema(type_hint):
        if typing.get_origin(type_hint) in (typing.Union, types.UnionType):
            # `str | list[str]` is a scalar that also accepts a batch. Members that are not scalars or lists of
            # scalars, like a tensor or None, are ignored.
            options = [schema for schema in map(parameter_schema, typing.get_args(type_hint)) if schema is not None]
            options = [option for option in options if option["type"] != "array"] or options
            order = list(SCALAR_TYPES.values())
            return min(options, key=lambda option: order.index(option.get("items", option)["type"]), default=None)
        if typing.get_origin(type_hint) in (list, tuple):
            args = [arg for arg in typing.get_args(type_hint) if arg is not Ellipsis]
            items = parameter_schema(args[0]) if args else None
            if items is None or items["type"] == "array":
                return None
            return {"type": "array", "items": items}
        if type_hint in SCALAR_TYPES:
            return {"type": SCALAR_TYPES[type_hint]}
        return None

    workflow_map = getattr(blocks, "_workflow_map", None)
    tasks = {}

    for workflow in workflow_map or [None]:
        if workflow is None:
            workflow_blocks, triggers = blocks, {}
        else:
            workflow_blocks = blocks.get_workflow(workflow)
            # A tuple lists alternative spellings of one workflow, e.g. `image` or `last_image`. The first one is
            # the one `get_workflow` resolved.
            triggers = workflow_map[workflow]
            triggers = triggers[0] if isinstance(triggers, tuple) else triggers
        label = f"workflow {workflow!r} of {blocks.__class__.__name__}" if workflow else blocks.__class__.__name__

        inputs, parameters = {}, {}
        for input_param in workflow_blocks.inputs:
            declared = (input_param.metadata or {}).get("gms")
            if input_param.name is None or (input_param.condition_type is None and declared is None):
                continue
            declared = dict(declared or {})
            name = declared.pop("name", input_param.name)
            if name in inputs or name in parameters:
                raise ValueError(
                    f"Two inputs of {label} are named {name!r} in the manifest. Give one of them another name with "
                    '`metadata={"gms": {"name": ...}}`.'
                )

            if input_param.condition_type is not None:
                spec = {"type": input_param.condition_type}
                if input_param.required or triggers.get(input_param.name) is True:
                    spec["required"] = True
                if input_param.condition_multiple:
                    spec["multiple"] = {}
                if input_param.description:
                    spec["description"] = input_param.description
                inputs[name] = {**spec, **declared}
                continue

            schema = {"type": declared.pop("type")} if "type" in declared else parameter_schema(input_param.type_hint)
            if schema is None:
                raise ValueError(
                    f"Input {input_param.name!r} of {label} is declared as a GMS parameter, but its `type_hint` "
                    f"({input_param.type_hint}) is not a number, a boolean, a string or a list of them. Give it one, "
                    'or set the type with `metadata={"gms": {"type": ...}}`.'
                )
            if isinstance(input_param.default, (bool, int, float, str)):
                schema["default"] = input_param.default
            elif isinstance(input_param.default, (list, tuple)) and schema["type"] == "array":
                schema["default"] = list(input_param.default)
            if input_param.description:
                schema["description"] = input_param.description
            parameters[name] = {**schema, **declared}

        # The guidance scale is not an input when a guider component applies the guidance: the guider holds it.
        for component in workflow_blocks.expected_components:
            guider_config = getattr(component, "config", None) or {}
            if component.name == "guider" and "guidance_scale" in guider_config and "guidance_scale" not in parameters:
                default = guider_config["guidance_scale"]
                parameters["guidance_scale"] = {"type": "number", "default": default, "min": 1.0, "max": 20.0}

        # The workflow's blocks also list their intermediate outputs, so the pipeline's outputs are read from the
        # full blocks and kept when this workflow produces them.
        workflow_outputs = {output.name for output in workflow_blocks.outputs}
        outputs = {}
        for output_param in blocks.outputs:
            declared = (output_param.metadata or {}).get("gms")
            if declared is None or output_param.name not in workflow_outputs:
                continue
            declared = dict(declared)
            name = declared.pop("name", output_param.name)
            if output_param.description:
                declared.setdefault("description", output_param.description)
            outputs[name] = declared

        if not inputs:
            raise ValueError(
                f"No input of {label} declares a `condition_type`, so its task would have no inputs. Declare it on "
                'the inputs that are conditions, e.g. `InputParam.template("prompt")` or '
                '`InputParam("lyrics", type_hint=str, condition_type="text")`.'
            )
        if not outputs:
            raise ValueError(
                f"No output of {label} declares a GMS output type, so its task would have no outputs. Declare it on "
                'the outputs of the pipeline, e.g. `OutputParam.template("images")` or '
                '`OutputParam("audio", metadata={"gms": {"type": "audio"}})`.'
            )

        if workflow is not None:
            task = WORKFLOW_TASKS.get(workflow, workflow)
            # e.g. a `text2image` workflow that returns a one-frame video is not the well-known `text_to_image`.
            if task in WELL_KNOWN_TASKS:
                canonical_inputs, canonical_output, _ = WELL_KNOWN_TASKS[task]
                if not set(canonical_inputs) <= set(inputs) or canonical_output not in outputs:
                    task = workflow
        else:
            # Blocks without workflows run one task, named after the media it requires and the output it produces.
            required = [spec["type"] for spec in inputs.values() if spec.get("required") and spec["type"] != "text"]
            task = f"{required[0] if required else 'text'}_to_{next(iter(outputs.values()))['type']}"
        tasks[task] = {"inputs": inputs, "outputs": outputs, "parameters": parameters}
        if task in WELL_KNOWN_TASKS:
            tasks[task] = {"description": WELL_KNOWN_TASKS[task][2], **tasks[task]}

    modalities_in, modalities_out = [], []
    for task in tasks.values():
        for spec in task["inputs"].values():
            modality = "image" if spec["type"] == "mask" else spec["type"]
            if modality != "text" and modality not in modalities_in:
                modalities_in.append(modality)
        for spec in task["outputs"].values():
            if spec["type"] not in modalities_out:
                modalities_out.append(spec["type"])

    return {"id": model_id, "modalities": {"in": modalities_in or ["text"], "out": modalities_out}, "tasks": tasks}


def save_gms_manifest(
    blocks,
    save_directory: str | os.PathLike,
    model_id: str,
    push_to_hub: bool = False,
    repo_id: str | None = None,
    subfolder: str | None = None,
    token: str | None = None,
    private: bool | None = None,
) -> dict[str, Any]:
    """
    Build the GMS manifest for `blocks` and write it as `gms.json` in `save_directory`.

    Args:
        blocks (`ModularPipelineBlocks`): The blocks of the pipeline.
        save_directory (`str` or `os.PathLike`): The directory to write `gms.json` to. Created if it does not exist.
        model_id (`str`): The manifest `id`, conventionally `"publisher/name"`.
        push_to_hub (`bool`, *optional*, defaults to `False`): Whether to also upload the file to the Hub.
        repo_id (`str`, *optional*): The repo to upload to. Defaults to `model_id`.
        subfolder (`str`, *optional*): A folder of the repo to upload the file to, in place of the root of the repo.
        token (`str`, *optional*): The token to use for the upload.
        private (`bool`, *optional*): Whether the repo is private, when the upload creates it.

    Returns:
        `dict`: The manifest.
    """
    manifest = derive_gms_manifest(blocks, model_id)
    os.makedirs(save_directory, exist_ok=True)
    manifest_path = os.path.join(save_directory, MANIFEST_FILENAME)
    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(manifest, indent=2) + "\n")

    if push_to_hub:
        repo_id = create_repo(repo_id or model_id, private=private, token=token, exist_ok=True).repo_id
        path_in_repo = f"{subfolder}/{MANIFEST_FILENAME}" if subfolder else MANIFEST_FILENAME
        upload_file(
            path_or_fileobj=manifest_path,
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            token=token,
            commit_message=f"Upload {path_in_repo}",
        )
    return manifest
