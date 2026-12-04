# Copyright 2026 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0.

from typing import TYPE_CHECKING

from ...utils import (
    DIFFUSERS_SLOW_IMPORT,
    _LazyModule,
)


_import_structure = {}

_import_structure["pipeline_rfd4_proteina"] = ["RFD4ProteinaPipeline"]

if TYPE_CHECKING or DIFFUSERS_SLOW_IMPORT:
    from .pipeline_rfd4_proteina import RFD4ProteinaPipeline
else:
    import sys

    sys.modules[__name__] = _LazyModule(__name__, globals()["__file__"], _import_structure, module_spec=__spec__)
