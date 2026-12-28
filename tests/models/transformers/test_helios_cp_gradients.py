import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from diffusers import ContextParallelConfig, HeliosTransformer3DModel


def _worker(rank, world, port, queue):
    import os

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    if torch._C._get_accelerator().type == "mps":

        class _Cpu:
            type = "cpu"

        torch._C._get_accelerator = lambda: _Cpu()

    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        config = dict(
            patch_size=(1, 2, 2),
            num_attention_heads=2,
            attention_head_dim=12,
            in_channels=4,
            out_channels=4,
            text_dim=16,
            freq_dim=256,
            ffn_dim=32,
            num_layers=40,
            cross_attn_norm=True,
            qk_norm="rms_norm_across_heads",
            rope_dim=(4, 4, 4),
            has_multi_term_memory_patch=True,
            guidance_cross_attn=True,
            zero_history_timestep=True,
            is_amplify_history=False,
        )
        generator = torch.Generator().manual_seed(0)

        def randn(*shape):
            return torch.randn(*shape, generator=generator, dtype=torch.float64)

        batch, channels, frames, height, width = 1, 4, 2, 16, 16
        inputs = dict(
            hidden_states=randn(batch, channels, frames, height, width),
            timestep=torch.tensor([500]),
            encoder_hidden_states=randn(batch, 12, 16),
            indices_hidden_states=torch.ones(batch, frames),
            indices_latents_history_short=torch.ones(batch, frames - 1),
            indices_latents_history_mid=torch.ones(batch, frames - 1),
            indices_latents_history_long=torch.ones(batch, (frames - 1) * 4),
            latents_history_short=randn(batch, channels, frames - 1, height, width),
            latents_history_mid=randn(batch, channels, frames - 1, height, width),
            latents_history_long=randn(batch, channels, (frames - 1) * 4, height, width),
        )

        def grads(parallel):
            torch.manual_seed(0)
            model = HeliosTransformer3DModel(**config).double()
            if parallel:
                model.enable_parallelism(config=ContextParallelConfig(ulysses_degree=world))
            output = model(**inputs, return_dict=False)[0]
            output.square().mean().backward()
            return {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}

        reference, parallel = grads(False), grads(True)
        reduced = {name: grad.clone() for name, grad in parallel.items()}
        for grad in reduced.values():
            dist.all_reduce(grad)
        if rank == 0:
            error = max(
                ((reduced[name] / world - reference[name]).abs().max() / reference[name].abs().max().clamp_min(1e-30)).item()
                for name in reference
            )
            queue.put(error)
    finally:
        dist.destroy_process_group()


def test_helios_context_parallel_gradient_mean_matches_one_process():
    world = 2
    queue = mp.get_context("spawn").Queue()
    processes = [
        mp.get_context("spawn").Process(target=_worker, args=(rank, world, 29561, queue)) for rank in range(world)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    assert all(process.exitcode == 0 for process in processes)
    assert queue.get() < 1e-5
