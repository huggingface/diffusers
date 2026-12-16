# DreamBooth training example for Ideogram 4.6 dev

[DreamBooth](https://huggingface.co/papers/2208.12242) is a method to personalize image generation models given just a few (3~5) images of a subject/concept.
[LoRA](https://huggingface.co/docs/peft/conceptual_guides/adapter#low-rank-adaptation-lora) is a popular parameter-efficient fine-tuning technique that allows you to achieve full-finetuning-like performance with a fraction of the learnable parameters.

`train_dreambooth_lora_ideogram4_6.py` shows how to implement LoRA DreamBooth training for [Ideogram 4.6 dev](https://github.com/huggingface/diffusers/blob/main/docs/source/en/api/pipelines/ideogram4_6.md).

> [!NOTE]
> **About the model**
>
> Ideogram 4.6 dev is a flow-matching text-to-image model with a few characteristics that are relevant for training:
> - Inference runs a single `transformer` pass per step, without classifier-free guidance. This trainer adds LoRA to that `transformer`.
> - Text conditioning comes from a **Qwen3-VL** multimodal text encoder (a fixed set of decoder layers is concatenated into the per-token features).

## Running locally with PyTorch

### Installing the dependencies

Before running the scripts, make sure to install the library's training dependencies:

**Important**

To make sure you can successfully run the latest versions of the example scripts, we highly recommend **installing from source** and keeping the install up to date as we update the example scripts frequently and install some example-specific requirements. To do this, execute the following steps in a new virtual environment:

```bash
git clone https://github.com/huggingface/diffusers
cd diffusers
pip install -e .
```

Then cd in the `examples/dreambooth` folder and run

```bash
pip install -r requirements_ideogram4_6.txt
```

Initialize an [🤗 Accelerate](https://github.com/huggingface/accelerate/) environment with:

```bash
accelerate config default
```

We use the PEFT library as the backend for LoRA training; make sure `peft>=0.11.1` is installed.

### Quantized (nf4) base — QLoRA

Ideogram 4.6 dev is a large model, so a pre-quantized **nf4** checkpoint (`bitsandbytes`) is a convenient base for low-memory LoRA training. When the base checkpoint is already quantized, the trainer detects it automatically — you do **not** need to pass `--bnb_quantization_config_path` (that flag is for quantizing a full-precision checkpoint on the fly). The LoRA adapter is trained on top of the frozen 4-bit base (QLoRA) and saved in full precision.

### FP8 base — SDNQ checkpoint

The trainer also supports **SDNQ fp8** checkpoints (about half the size of the bf16 weights). Training from one requires the [`sdnq`](https://github.com/Disty0/sdnq) library (`pip install sdnq`), which registers the backend needed to load the checkpoint. There are two ways to train from it:

**1. Train directly in fp8 — `--do_fp8_training`.** Pass `--do_fp8_training` with the SDNQ checkpoint as the base. The transformer is converted in place to SDNQ's training format and trained with fp8 scaled matmul on the forward and backward pass, keeping the weights in fp8 — the lowest-VRAM option. The LoRA adapter is still trained and saved in full precision.

```bash
accelerate launch train_dreambooth_lora_ideogram4_6.py \
  --pretrained_model_name_or_path="Disty0/Ideogram-4-SDNQ-FP8" \
  --do_fp8_training \
  --dataset_name="Norod78/Yarn-art-style" \
  --output_dir="trained-ideogram4_6-lora-fp8" \
  --instance_prompt="$INSTANCE_PROMPT" \
  --resolution=1024 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --gradient_checkpointing \
  --rank=16 \
  --optimizer="adamw" \
  --learning_rate=1e-4 \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --max_train_steps=500 \
  --mixed_precision="bf16" \
  --disable_training_autocast \
  --seed="0"
```

> [!NOTE]
> `--do_fp8_training` chooses its path from the checkpoint. An already-SDNQ-quantized base (fp8 or 4-bit) is trained in-place in fp8 as above. A **full-precision** base is instead converted to fp8 with [torchao](https://github.com/pytorch/ao), which gives fp8 *compute* but keeps bf16 storage (no memory saving). A `bitsandbytes` nf4 checkpoint is rejected — it is already a 4-bit QLoRA base, so train it without this flag (see above).

**2. Dequantize to bf16, then train.** Without `--do_fp8_training`, the trainer dequantizes the SDNQ transformer to bf16 on load and trains a standard bf16 LoRA — the same command as above, just omitting `--do_fp8_training`. This follows the regular bf16 training path but loads the transformer in full precision, so it uses more memory than option 1; combine it with the [memory optimizations](#memory-optimizations) below as needed.

## Prompt format

> [!IMPORTANT]
> Ideogram 4.6 dev is trained on structured **JSON captions** — a single-line JSON object that exhaustively describes the image — rather than free-form text. Plain text works, but the model understands the JSON structure natively, so captions in the schema generally train and generate best.

A caption is a JSON object; commonly used fields (see the upstream [ideogram-oss/ideogram-4-6](https://github.com/ideogram-oss/ideogram-4-6) prompt docs for the full schema) include:
- `high_level_description` — a one-line summary of the whole image.
- `compositional_deconstruction` — spatial layout, with a `background` string and an `elements` array; each element has a `type` (e.g. `"obj"`, `"text"`) and a `desc`.
- `colour_palette` — an array of hex colors to steer the image's color scheme.
- `bbox` — bounding-box coordinates for explicit placement of subjects, text, and background regions.

For best results, make each training caption describe its image as exhaustively as the schema allows.

For `--caption_column` / `--instance_prompt` (and at inference):
- **Recommended:** provide captions already in Ideogram 4.6 dev's JSON caption schema.
- Or pass `--upsample_prompt` to rewrite free-form captions into the JSON schema during caching with Ideogram's magic-prompt LoRA, loaded from the `magic_prompt_lora/` folder of `--pretrained_model_name_or_path` (needs `peft`). The blocks that run it load from the [modular prompt enhancer](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-prompt-enhancer) with `trust_remote_code=True` (`--prompt_enhancer_name_or_path`).
- At inference, rewrite a short prompt into the schema with the [modular prompt enhancer](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-prompt-enhancer) (see the [Ideogram 4.6 docs](https://huggingface.co/docs/diffusers/main/en/api/pipelines/ideogram4_6#prompt-upsampling)), or pass a caption that is already in it.

## Training example

For this example we use the [`Norod78/Yarn-art-style`](https://huggingface.co/datasets/Norod78/Yarn-art-style) dataset:

```bash
export MODEL_NAME="ideogram-ai/Ideogram-4.6-dev"
export OUTPUT_DIR="trained-ideogram4_6-lora"
# Ideogram 4.6 dev expects a structured JSON caption (see "Prompt format" above).
export INSTANCE_PROMPT='{"high_level_description":"A puppy in a soft yarn-art style","compositional_deconstruction":{"background":"a plain cream studio backdrop","elements":[{"type":"obj","desc":"a small fluffy puppy crocheted from multicolored yarn, sitting upright and facing the viewer"}]}}'

accelerate launch train_dreambooth_lora_ideogram4_6.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --dataset_name="Norod78/Yarn-art-style" \
  --output_dir=$OUTPUT_DIR \
  --instance_prompt="$INSTANCE_PROMPT" \
  --training_adapter_path="ostris/ideogram_4_training_adapter/ideogram46_training_adapter_v1.safetensors" \
  --rank=32 \
  --lora_alpha=32 \
  --lora_layers="to_q,to_k,to_v,to_out.0,w1,w2,w3,adaln_modulation" \
  --aspect_ratio_buckets="1024,1024;832,1248;1248,832;880,1168;1168,880" \
  --train_batch_size=1 \
  --gradient_accumulation_steps=1 \
  --gradient_checkpointing \
  --use_8bit_adam \
  --learning_rate=1e-4 \
  --adam_weight_decay=1e-4 \
  --lr_scheduler="constant" \
  --weighting_scheme="none" \
  --caption_dropout_prob=0.05 \
  --max_train_steps=3000 \
  --mixed_precision="bf16" \
  --disable_training_autocast \
  --seed="0"
```

These settings follow [ai-toolkit](https://github.com/ostris/ai-toolkit)'s defaults for Ideogram 4.6, and train with a de-distillation adapter (see [below](#training-with-a-de-distillation-adapter)). [linoyts/ideogram-4.6-yarn-art-lora](https://huggingface.co/linoyts/ideogram-4.6-yarn-art-lora) is a LoRA trained this way.

> [!IMPORTANT]
> Pass `--disable_training_autocast` when training Ideogram 4.6 dev. Its forward is sensitive to mixed-precision autocast (bf16 → gray/noisy, fp16 → NaN), so training under accelerate's autocast makes the LoRA learn against corrupted predictions and produce fried outputs at inference. The flag disables the autocast wrapper and casts the transformer inputs to the weight dtype explicitly, matching the (autocast-free) inference path.

To track training with Weights & Biases add `--report_to="wandb"`, and to add periodic samples add `--validation_prompt="$INSTANCE_PROMPT" --validation_epochs=25` (a JSON caption, like the training prompt).

> [!NOTE]
> By default the LoRA weights are saved locally to `--output_dir`. To upload them to the Hub, add `--push_to_hub` (and `--hub_model_id`). Keep private datasets/LoRAs in private repos.

### Training with a de-distillation adapter

Ideogram 4.6 dev is distilled: it samples in 12 steps without classifier-free guidance. Training a LoRA directly on these weights can undo part of the distillation. [Ostris](https://huggingface.co/ostris) released a [training adapter](https://huggingface.co/ostris/ideogram_4_training_adapter) for this, a LoRA meant to be used only while training. The training example above passes it with `--training_adapter_path`: the adapter is fused into the frozen transformer before your LoRA is added, only your LoRA is saved, and inference runs on the original model as usual.

The adapter needs a non-quantized base. Validation images generated during training include the adapter, while the final validation and inference run without it.

## Memory optimizations

Many of these can be combined:

- `--cache_latents` — pre-encode images with the VAE, then free it.
- `--offload` — offload the VAE / text encoder to CPU when not in use.
- `--gradient_accumulation_steps` — accumulate gradients to use a smaller effective batch.
- `--gradient_checkpointing` — recompute activations in the backward pass to save memory (slower).
- `--use_8bit_adam` — 8-bit AdamW optimizer (`bitsandbytes`); only applies to the `adamw` optimizer.
- `--resolution` — lower the training resolution (images are resized/cropped to this). Must be a multiple of 16; Ideogram 4.6 dev supports 256–2048.
- `--rank` — lower the LoRA rank for fewer trainable parameters.

### Precision of saved LoRA layers

By default the trained LoRA layers are saved in the training precision (e.g. `bf16` with `--mixed_precision="bf16"`). Pass `--upcast_before_saving` to save them in `float32` instead.

## Inference

After training, load the base pipeline and your LoRA:

```python
import torch
from diffusers import Ideogram46Pipeline

pipeline = Ideogram46Pipeline.from_pretrained("ideogram-ai/Ideogram-4.6-dev", dtype=torch.bfloat16)
pipeline.to("cuda")
pipeline.load_lora_weights("trained-ideogram4_6-lora", weight_name="pytorch_lora_weights.safetensors")

# Ideogram 4.6 dev expects a structured JSON caption.
prompt = '{"high_level_description":"A puppy in a soft yarn-art style","compositional_deconstruction":{"background":"a plain cream studio backdrop","elements":[{"type":"obj","desc":"a small fluffy puppy crocheted from multicolored yarn, sitting upright and facing the viewer"}]}}'
image = pipeline(prompt, height=1024, width=1024).images[0]
image.save("ideogram4_6_lora.png")
```
