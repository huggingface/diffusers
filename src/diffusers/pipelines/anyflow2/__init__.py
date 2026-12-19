# Copyright 2026 The AnyFlow Team, NVIDIA Corp., and The HuggingFace Team. All rights reserved.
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

from typing import TYPE_CHECKING

from ...utils import (
    DIFFUSERS_SLOW_IMPORT,
    OptionalDependencyNotAvailable,
    _LazyModule,
    get_objects_from_module,
    is_torch_available,
    is_transformers_available,
)


_dummy_objects = {}
_import_structure = {}

try:
    if not (is_transformers_available() and is_torch_available()):
        raise OptionalDependencyNotAvailable()
except OptionalDependencyNotAvailable:
    from ...utils import dummy_torch_and_transformers_objects

    _dummy_objects.update(get_objects_from_module(dummy_torch_and_transformers_objects))
else:
    _import_structure["pipeline_flux1_anyflow2"] = ["Flux1AnyFlow2Pipeline"]
    _import_structure["pipeline_flux3_anyflow2"] = ["Flux3AnyFlow2Pipeline"]
    _import_structure["pipeline_minimax_h3_anyflow2"] = [
        "MiniMaxH3AnyFlow2Blocks",
        "MiniMaxH3AnyFlow2T2VAPipeline",
    ]
    _import_structure["pipeline_minimax_h3_ref2va_anyflow2"] = [
        "MiniMaxH3AnyFlow2Ref2VABlocks",
        "MiniMaxH3AnyFlow2Ref2VAPipeline",
    ]
    _import_structure["pipeline_wan_anyflow2"] = ["WanAnyFlow2Pipeline"]

if TYPE_CHECKING or DIFFUSERS_SLOW_IMPORT:
    try:
        if not (is_transformers_available() and is_torch_available()):
            raise OptionalDependencyNotAvailable()
    except OptionalDependencyNotAvailable:
        from ...utils.dummy_torch_and_transformers_objects import *  # noqa F403
    else:
        from .pipeline_flux1_anyflow2 import Flux1AnyFlow2Pipeline
        from .pipeline_flux3_anyflow2 import Flux3AnyFlow2Pipeline
        from .pipeline_minimax_h3_anyflow2 import MiniMaxH3AnyFlow2Blocks, MiniMaxH3AnyFlow2T2VAPipeline
        from .pipeline_minimax_h3_ref2va_anyflow2 import MiniMaxH3AnyFlow2Ref2VABlocks, MiniMaxH3AnyFlow2Ref2VAPipeline
        from .pipeline_wan_anyflow2 import WanAnyFlow2Pipeline
else:
    import sys

    sys.modules[__name__] = _LazyModule(
        __name__,
        globals()["__file__"],
        _import_structure,
        module_spec=__spec__,
    )
    for name, value in _dummy_objects.items():
        setattr(sys.modules[__name__], name, value)
