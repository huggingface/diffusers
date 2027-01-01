# Correction Training for SiT and SiT-REPA

[Correction Training](https://sunovivid.github.io/correction-training/) improves image generation with a learned corrector. At each sampling step, the denoiser makes a prediction, and the corrector refines it before the sampler advances. The released SiT and SiT-REPA packages contain the denoiser, corrector, VAE, and sampling code.

## Generate images

Load either checkpoint with `ModularPipeline`. The packages use ImageNet class labels: `207` is a golden retriever and `985` is a daisy.

| Model | Hub repository | Default SDE steps | Default corrections per step |
|---|---|---|---|
| SiT | [sunovivid/correction-training-sit](https://huggingface.co/sunovivid/correction-training-sit) | 83 | 2 |
| SiT-REPA | [sunovivid/correction-training-sit-repa](https://huggingface.co/sunovivid/correction-training-sit-repa) | 250 | 6 |

```py
import torch
from diffusers import ModularPipeline

model_id = "sunovivid/correction-training-sit"
pipeline = ModularPipeline.from_pretrained(model_id, trust_remote_code=True)
pipeline.load_components(dtype=torch.float32, trust_remote_code=True)
pipeline.to("cuda")

images = pipeline(
    class_labels=[207, 985],
    generator=torch.Generator("cpu").manual_seed(42),
    output="images",
)
images[0].save("golden-retriever.png")
images[1].save("daisy.png")
```

For SiT-REPA, change `model_id` to `"sunovivid/correction-training-sit-repa"`. Both packages load the networks in FP32. SiT-REPA performs the solver updates in FP64, as in the original implementation. The package selects these settings automatically.

## Compare correction counts

The correction count, `K`, is controlled by `corrections_per_step`. Set it to `0` to sample with the base denoiser alone. Larger values reuse the corrector more times at each sampling step. With the number of denoising steps held fixed, increasing `K` adds computation.

Reset the generator for each run to keep the initial noise and stochastic sampling noise the same across correction counts:

```py
for correction_count in [0, 1, 2, 4, 6]:
    images = pipeline(
        class_labels=[207, 985],
        corrections_per_step=correction_count,
        generator=torch.Generator("cpu").manual_seed(42),
        output="images",
    )
    for class_label, image in zip([207, 985], images):
        image.save(f"class-{class_label}-K-{correction_count}.png")
```

The comparisons below use the same initial noise and sampling noise across each row. SiT uses 83 SDE steps, and SiT-REPA uses 250. CFG is disabled in both comparisons. The SiT example shows the petals becoming more clearly separated as correction increases. The amount and type of change depend on the sample and checkpoint.

### SiT

![SiT samples at K=0, 1, 2, 4, and 6, with a golden retriever in the first row and a daisy in the second row.](https://huggingface.co/datasets/sunovivid/correction-training-documentation-images/resolve/d93797d3a6e4ae6124e402ce07cbae87235401ec/correction-training-sit-k-comparison.png)

### SiT-REPA

![SiT-REPA samples at K=0, 1, 2, 4, and 6, with a golden retriever in the first row and a daisy in the second row.](https://huggingface.co/datasets/sunovivid/correction-training-documentation-images/resolve/d93797d3a6e4ae6124e402ce07cbae87235401ec/correction-training-sit-repa-k-comparison.png)

You can change the denoising step count separately with `num_inference_steps`. The defaults above provide a starting point for each released checkpoint.

## Compare at a fixed NFE budget

With CFG disabled and correction applied at every sampling step, these SDE samplers use `num_inference_steps * (1 + corrections_per_step)` network evaluations (NFE). Each evaluation is one denoiser or corrector call. To compare different values of `K` at a fixed NFE budget, reduce the denoising step count as `K` increases.

The following example uses exactly 210 evaluations per image. This budget is divisible by every `1 + K` in the comparison:

| Corrections per step (`K`) | Denoising steps | Total network evaluations |
|---|---|---|
| 0 | 210 | 210 |
| 1 | 105 | 210 |
| 2 | 70 | 210 |
| 4 | 42 | 210 |
| 6 | 30 | 210 |

```py
evaluation_budget = 210

for correction_count in [0, 1, 2, 4, 6]:
    denoising_steps, remainder = divmod(evaluation_budget, 1 + correction_count)
    if remainder:
        raise ValueError("The evaluation budget must be divisible by 1 + K.")
    images = pipeline(
        class_labels=[207, 985],
        num_inference_steps=denoising_steps,
        corrections_per_step=correction_count,
        generator=torch.Generator("cpu").manual_seed(42),
        output="images",
    )
    for class_label, image in zip([207, 985], images):
        image.save(f"class-{class_label}-K-{correction_count}-NFE-{evaluation_budget}.png")
```

The comparisons below share the same initial noise and use no CFG. They illustrate how samples change when a fixed budget is divided between denoising and correction.

### SiT

![SiT samples with K=0, 1, 2, 4, and 6 at exactly 210 network evaluations per image.](https://huggingface.co/datasets/sunovivid/correction-training-documentation-images/resolve/d93797d3a6e4ae6124e402ce07cbae87235401ec/correction-training-sit-fixed-nfe.png)

### SiT-REPA

![SiT-REPA samples with K=0, 1, 2, 4, and 6 at exactly 210 network evaluations per image.](https://huggingface.co/datasets/sunovivid/correction-training-documentation-images/resolve/d93797d3a6e4ae6124e402ce07cbae87235401ec/correction-training-sit-repa-fixed-nfe.png)

## Save and reload

Use the package's `save_pipeline` helper to save the weights, custom code, and scheduler settings together. Calling `pipeline.save_pretrained` alone does not include the custom blocks.

```py
pipeline.blocks.save_pipeline(pipeline, "./saved-correction-training")

restored = ModularPipeline.from_pretrained("./saved-correction-training", trust_remote_code=True)
restored.load_components(dtype=torch.float32, trust_remote_code=True)
restored.to("cuda")

restored_images = restored(
    class_labels=[207, 985],
    corrections_per_step=0,
    generator=torch.Generator("cpu").manual_seed(42),
    output="images",
)
restored_images[0].save("restored-baseline.png")
```

## Run from the command line

From a Diffusers checkout, run [the inference script](./inference.py). The same options work for both Hub repositories:

```bash
python examples/research_projects/correction_training/inference.py \
  --model sunovivid/correction-training-sit-repa \
  --corrections_per_step 6 \
  --seed 42 \
  --trust_remote_code \
  --output correction.png
```
