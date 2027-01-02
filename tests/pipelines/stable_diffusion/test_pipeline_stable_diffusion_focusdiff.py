import torch

from diffusers import StableDiffusionFocusDiffPipeline

from ..testing_utils import MemoryTesterMixin
from .editing_test_utils import EditingTesterConfig, EditingTesterMixin


class StableDiffusionFocusDiffPipelineTesterConfig(EditingTesterConfig):
    pipeline_class = StableDiffusionFocusDiffPipeline

    def get_dummy_inputs(self):
        return dict(super().get_dummy_inputs(), blur_kernel=5, blur_sigma=1.0)


class TestStableDiffusionFocusDiffPipeline(StableDiffusionFocusDiffPipelineTesterConfig, EditingTesterMixin):
    def test_refocused_branch(self):
        pipe = self.get_pipeline()
        inputs = self.get_dummy_inputs()
        refocused = pipe(**inputs).images
        erased = pipe(**inputs, do_erase=True).images
        inputs["blur_kernel"] = 1
        unblurred = pipe(**inputs).images
        assert not torch.allclose(refocused, erased)
        assert not torch.allclose(refocused, unblurred)


class TestStableDiffusionFocusDiffPipelineMemory(StableDiffusionFocusDiffPipelineTesterConfig, MemoryTesterMixin):
    pass
