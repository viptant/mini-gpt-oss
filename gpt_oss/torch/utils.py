import os
import torch
import torch.distributed as dist


def suppress_output(rank):
    """Suppress printing on the current device. Force printing with `force=True`."""
    import builtins as __builtin__
    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if force:
            builtin_print("rank #%d:" % rank, *args, **kwargs)
        elif rank == 0:
            builtin_print(*args, **kwargs)

    __builtin__.print = print


def init_distributed(device: str | None = None) -> torch.device:
    """Initialize the model for distributed or single-device inference."""
    # Initialize distributed inference
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    use_cuda = device != "cpu" and torch.cuda.is_available()
    if world_size > 1:
        backend = "nccl" if use_cuda else "gloo"
        dist.init_process_group(
            backend=backend, init_method="env://", world_size=world_size, rank=rank
        )
    if use_cuda:
        torch.cuda.set_device(rank)
        resolved_device = torch.device(f"cuda:{rank}")
        # Warm up NCCL to avoid first-time latency
        if world_size > 1:
            x = torch.ones(1, device=resolved_device)
            dist.all_reduce(x)
            torch.cuda.synchronize(resolved_device)
    else:
        resolved_device = torch.device("cpu")

    suppress_output(rank)
    return resolved_device
