import unittest

import torch

from diffusers.guiders import AutoGuidance, PerturbedAttentionGuidance, SkipLayerGuidance, SmoothedEnergyGuidance
from diffusers.models.attention_processor import Attention
from diffusers.modular_pipelines.modular_pipeline import BlockState


class GuidanceLayersTests(unittest.TestCase):
    def test_layer_indices(self):
        for layers in (0, [0, 2]):
            expected = [0] if isinstance(layers, int) else layers
            configs = (
                SkipLayerGuidance(skip_layer_guidance_layers=layers).skip_layer_config,
                AutoGuidance(auto_guidance_layers=layers, dropout=1.0).auto_guidance_config,
                PerturbedAttentionGuidance(perturbed_guidance_layers=layers).skip_layer_config,
                SmoothedEnergyGuidance(seg_guidance_layers=layers).seg_guidance_config,
            )
            for config in configs:
                self.assertEqual([index for entry in config for index in entry.indices], expected)

    @torch.no_grad()
    def test_smoothed_energy_hook_lifecycle(self):
        denoiser = torch.nn.Module()
        attention = Attention(query_dim=4, heads=1, dim_head=4)
        denoiser.transformer_blocks = torch.nn.ModuleList([attention])
        torch.nn.init.eye_(attention.to_q.weight)
        inputs = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)
        blurred = inputs.mean(dim=1, keepdim=True).expand_as(inputs)

        for scale in (7.5, 1.0):
            guider = SmoothedEnergyGuidance(guidance_scale=scale, seg_guidance_layers=0, seg_blur_sigma=1.0)
            for step in (0, 1, 2):
                guider.set_state(step=step, num_inference_steps=3, timestep=torch.tensor(1))
                batches = guider.prepare_inputs({"context": (inputs, -inputs)})
                state = BlockState(positive=inputs, negative=-inputs)
                state_batches = guider.prepare_inputs_from_block_state(state, {"context": ("positive", "negative")})
                self.assertEqual(len(batches), 1 + int(scale != 1.0) + int(step > 0))
                self.assertEqual(len(state_batches), len(batches))
                for i, batch in enumerate(batches):
                    torch.testing.assert_close(state_batches[i].context, batch.context)
                    guider.prepare_models(denoiser)
                    if step > 0 and i == len(batches) - 1:
                        torch.testing.assert_close(batch.context, inputs)
                        torch.testing.assert_close(attention.to_q(inputs), blurred)
                    else:
                        torch.testing.assert_close(attention.to_q(inputs), inputs)
                    guider.cleanup_models(denoiser)
                    torch.testing.assert_close(attention.to_q(inputs), inputs)
