"""BF16 replay on tiles of 64 tokens per expert, retaining every routed token."""

import torch
from torch.nn import functional as F

from experiments.cale import pivot_tally_gpu as tally
from experiments.cale.causal_stats import check


def tiles(idx):
    # Sort by expert. Consecutive tiles of an expert each have 64 slots.
    ids, order = idx.flatten().sort()
    hist = torch.zeros(256, device=idx.device, dtype=torch.long)
    hist.scatter_add_(0, ids.long(), torch.ones_like(order))
    size = (hist + 63) // 64
    first = hist.cumsum(0) - hist
    base = size.cumsum(0) - size
    slots = torch.arange(len(ids), device=ids.device) + (64 * base - first)[ids.long()]
    experts = torch.arange(256, device=idx.device).repeat_interleave(size)
    tokens = torch.zeros(len(experts) * 64, device=idx.device, dtype=torch.long)
    tokens[slots] = order // 8
    undo = torch.empty_like(order)
    undo[order] = slots
    return experts, tokens.view(-1, 64), undo


def packed(ex, x, idx, w):
    from transformers.integrations.moe import _weighted_sum

    check(
        len(x) > 0 and idx.shape == w.shape == (len(x), 8) and len(ex.gu) == 256,
        "experts",
    )
    ids, tokens, undo = tiles(idx)
    # A short tail can select a different BF16 reduction kernel. Never shrink
    # the last batch. Unused tile outputs cannot be referenced through undo.
    pad = -len(ids) % 128
    ids = F.pad(ids, (0, pad))
    tokens = F.pad(tokens, (0, 0, 0, pad))
    values = []
    for experts, rows in zip(ids.split(128), tokens.split(128), strict=True):
        a = x.index_select(0, rows.flatten()).view(len(experts), 64, -1)
        g, u = torch.bmm(a, ex.gu.index_select(0, experts).transpose(1, 2)).chunk(2, -1)
        y = torch.bmm(F.silu(g) * u, ex.down.index_select(0, experts).transpose(1, 2))
        values.append(y)
    routed = torch.cat(values).flatten(0, 1).index_select(0, undo).view(len(x), 8, -1)
    return _weighted_sum(routed, w).to(x.dtype)


def fixed(ex, *args):
    return torch.cat(
        [
            tally.fixed(ex, *(v.contiguous() for v in values))
            for values in zip(*(arg.split(64) for arg in args), strict=True)
        ]
    )


class Fold(torch.nn.Module):
    """Only share the first 40 tokens if inputs, routing and weights are identical."""

    def __init__(self, ex):
        super().__init__()
        self.ex = ex
        self.calls = self.audits = self.full = self.fallback = 0

    def forward(self, x, idx, w):
        check(len(x) == 4096 and idx.shape == w.shape == (4096, 8), "batch")
        args = (x, idx, w)
        order = torch.arange(4096, device=x.device).view(64, 64)
        ix = torch.cat((order[0, :40], order[:, 40:].flatten()))
        back = torch.cat(
            [
                order[:1, :40].expand(64, -1),
                torch.arange(40, 1576, device=x.device).view(64, 24),
            ],
            1,
        ).flatten()
        compact = tuple(v.index_select(0, ix) for v in args)
        if not all(
            v.equal(c.index_select(0, back)) for v, c in zip(args, compact, strict=True)
        ):
            self.fallback += 1
            compact = args
            back = order.flatten()
        y = packed(self.ex, *compact).index_select(0, back)
        if self.calls == 0:
            check(fixed(self.ex, *args).equal(y), "complete BF16 grid")
            self.full += 1
        else:
            pos = 64 * ((self.calls * 19) % 64)
            sl = slice(pos, pos + 64)
            check(
                tally.fixed(self.ex, *(v[sl] for v in args)).equal(y[sl]),
                "sampled BF16 grid",
            )
            self.audits += 1
        self.calls += 1
        return y
