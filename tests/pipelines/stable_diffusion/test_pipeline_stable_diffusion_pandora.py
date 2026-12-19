import torch

from diffusers import StableDiffusionPANDORAPipeline

from ..testing_utils import MemoryTesterMixin
from .editing_test_utils import EditingTesterConfig, EditingTesterMixin


class StableDiffusionPANDORAPipelineTesterConfig(EditingTesterConfig):
    pipeline_class = StableDiffusionPANDORAPipeline

    required_input_params_in_call_signature = frozenset(["image", "mask_image"])

    def get_dummy_inputs(self):
        inputs = super().get_dummy_inputs()
        inputs.pop("prompt")
        return dict(inputs, border_size=3)


class TestStableDiffusionPANDORAPipeline(StableDiffusionPANDORAPipelineTesterConfig, EditingTesterMixin):
    def test_dissolution_and_local_guidance(self):
        pipe = self.get_pipeline()
        inputs = self.get_dummy_inputs()
        removed = pipe(**inputs).images
        unguided = pipe(**inputs, guidance_scale_ladg=1.0).images
        unchanged_attention = pipe(**inputs, step_query=0).images
        assert not torch.allclose(removed, unguided)
        assert not torch.allclose(removed, unchanged_attention)


class TestStableDiffusionPANDORAPipelineMemory(StableDiffusionPANDORAPipelineTesterConfig, MemoryTesterMixin):
    pass
