import torch

from diffusers import StableDiffusionCPAMPipeline

from ..testing_utils import MemoryTesterMixin
from .editing_test_utils import EditingTesterConfig, EditingTesterMixin


class StableDiffusionCPAMPipelineTesterConfig(EditingTesterConfig):
    pipeline_class = StableDiffusionCPAMPipeline


class TestStableDiffusionCPAMPipeline(StableDiffusionCPAMPipelineTesterConfig, EditingTesterMixin):
    def test_background_and_refinement(self):
        pipe = self.get_pipeline()
        inputs = self.get_dummy_inputs()
        edited = pipe(**inputs).images
        background = pipe(**inputs, object_type="background").images
        fixed = pipe(**inputs, step_change_mask=3).images
        assert not torch.allclose(edited, background)
        assert not torch.allclose(edited, fixed)


class TestStableDiffusionCPAMPipelineMemory(StableDiffusionCPAMPipelineTesterConfig, MemoryTesterMixin):
    pass
