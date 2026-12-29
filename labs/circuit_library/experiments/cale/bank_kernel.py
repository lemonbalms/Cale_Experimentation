"""Constant position grid for each expert. No MoE capacity limit or route changes."""

import torch
from torch.nn import functional as F


def grid(ex, x, idx):
    # Row t in every expert always uses token t. Discard unselected outputs.
    g, u = torch.bmm(x.expand(len(ex.gu), -1, -1), ex.gu.transpose(1, 2)).chunk(2, -1)
    y = torch.bmm(F.silu(g) * u, ex.down.transpose(1, 2))
    return y[idx, torch.arange(len(x), device=x.device)[:, None]]


def fixed(ex, args, raw):
    from transformers.integrations.moe import _weighted_sum

    x, idx, w = args[:3]
    if len(x) != 94 or idx.shape != (94, 8) or len(ex.gu) != 256:
        raise ValueError("unexpected expert grid")
    return _weighted_sum(grid(ex, x, idx), w).to(x.dtype)
