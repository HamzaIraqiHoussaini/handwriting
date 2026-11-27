from __future__ import annotations

import torch
import torch.nn as nn


def group_norm(channels: int) -> nn.GroupNorm:
    groups = 8
    while channels % groups != 0:
        groups //= 2
    return nn.GroupNorm(groups, channels)


def timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    frequencies = torch.exp(
        -torch.log(torch.tensor(10000.0, device=timesteps.device))
        * torch.arange(half, device=timesteps.device)
        / half
    )
    arguments = timesteps.float()[:, None] * frequencies[None]
    return torch.cat([arguments.sin(), arguments.cos()], dim=-1)
