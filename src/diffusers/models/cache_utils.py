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

from contextlib import contextmanager

from ..utils.logging import get_logger


logger = get_logger(__name__)  # pylint: disable=invalid-name


class CacheMixin:
    r"""
    A class for enable/disabling caching techniques on diffusion models.

    Supported caching techniques:
        - [Pyramid Attention Broadcast](https://huggingface.co/papers/2408.12588)
        - [FasterCache](https://huggingface.co/papers/2410.19355)
        - [FirstBlockCache](https://github.com/chengzeyi/ParaAttention/blob/7a266123671b55e7e5a2fe9af3121f07a36afc78/README.md#first-block-cache-our-dynamic-caching)
        - [SeaCache](https://huggingface.co/papers/2602.18993)
    """

    _cache_config = None

    @property
    def is_cache_enabled(self) -> bool:
        return self._cache_config is not None

    def enable_cache(self, config) -> None:
        r"""
        Enable caching techniques on the model.

        Args:
            config (`PyramidAttentionBroadcastConfig | FasterCacheConfig | FirstBlockCacheConfig | SeaCacheConfig | TextKVCacheConfig`):
                The configuration for applying the caching technique. Currently supported caching techniques are:
                    - [`~hooks.PyramidAttentionBroadcastConfig`]
                    - [`~hooks.FasterCacheConfig`]
                    - [`~hooks.FirstBlockCacheConfig`]
                    - [`~hooks.SeaCacheConfig`]
                    - [`~hooks.TextKVCacheConfig`]

        Example:

        ```python
        >>> import torch
        >>> from diffusers import CogVideoXPipeline, PyramidAttentionBroadcastConfig

        >>> pipe = CogVideoXPipeline.from_pretrained("THUDM/CogVideoX-5b", torch_dtype=torch.bfloat16)
        >>> pipe.to("cuda")

        >>> config = PyramidAttentionBroadcastConfig(
        ...     spatial_attention_block_skip_range=2,
        ...     spatial_attention_timestep_skip_range=(100, 800),
        ... )
        >>> pipe.transformer.enable_cache(config)
        ```
        """

        from ..hooks.cache import CacheConfig

        if self.is_cache_enabled:
            raise ValueError(
                f"Caching has already been enabled with {type(self._cache_config)}. To apply a new caching technique, please disable the existing one first."
            )
        if not isinstance(config, CacheConfig):
            raise ValueError(
                f"Cache config {type(config)} is not supported. Cache configs must subclass `CacheConfig`."
            )

        config.apply(self)
        self._cache_config = config

    def disable_cache(self) -> None:
        from ..hooks import HookRegistry

        if self._cache_config is None:
            logger.warning("Caching techniques have not been enabled, so there's nothing to disable.")
            return

        registry = HookRegistry.check_if_exists_or_initialize(self)
        for hook_name in self._cache_config._hook_names:
            registry.remove_hook(hook_name, recurse=True)

        self._cache_config = None

    def _reset_stateful_cache(self) -> None:
        from ..hooks.cache import CacheState

        CacheState.get(self).reset()

    @contextmanager
    def cache_context(self, name: str, **kwargs):
        r"""Context manager that provides information for cache management.

        `name` is the name of the denoising call, usually `"cond"` or `"uncond"`. The keyword arguments describe where
        the denoising loop is — see `CacheContext` for the accepted fields, e.g. `cache_context("cond", step_index=i,
        sigma=sigma)`.
        """
        from ..hooks.cache import CacheContext, CacheState

        cache_state = CacheState.get(self)
        cache_state.context = CacheContext(name, **kwargs)

        try:
            yield
        finally:
            cache_state.context = None
