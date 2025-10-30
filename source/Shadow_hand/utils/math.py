import torch


def remap_scale(x: torch.Tensor, src: tuple[float, float], dst: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Linearly map values from source range to destination range."""
    low_src, high_src = src
    low_dst, high_dst = dst
    low_src = torch.tensor(low_src, device=x.device, dtype=x.dtype)
    high_src = torch.tensor(high_src, device=x.device, dtype=x.dtype)
    return (x - low_src) / (high_src - low_src) * (high_dst - low_dst) + low_dst
