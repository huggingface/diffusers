from typing import TYPE_CHECKING

from ...utils import (
    DIFFUSERS_SLOW_IMPORT,
    _LazyModule,
    is_transformers_available,
)


_import_structure = {
    "scheduling_karras_ve": ["KarrasVeScheduler"],
    "scheduling_sde_vp": ["ScoreSdeVpScheduler"],
}

if TYPE_CHECKING or DIFFUSERS_SLOW_IMPORT:
    from .scheduling_karras_ve import KarrasVeScheduler
    from .scheduling_sde_vp import ScoreSdeVpScheduler


else:
    import sys

    sys.modules[__name__] = _LazyModule(
        __name__,
        globals()["__file__"],
        _import_structure,
        module_spec=__spec__,
    )
