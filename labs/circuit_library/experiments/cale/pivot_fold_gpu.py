"""Reuse identical routed tokens after proving equality of inputs, routes and weights."""

import torch

from experiments.cale import pivot_tally_gpu as tally
from experiments.cale.causal_stats import check


def plan(device, rotated):
    # Each prompt is 64 tokens. The first 40 are shared across the batch,
    # and within a matched pair only token 55 differs. Verify this per layer.
    order = torch.arange(64, device=device)
    if rotated:
        order = (order + 17) % 64
    rows = 64 * order[:, None] + torch.arange(64, device=device)
    unique = torch.cat(
        [rows[0, :40], rows[::2, 40:55].flatten(), rows[:, 55:].flatten()]
    )
    back = torch.empty_like(rows)
    back[order, :40] = torch.arange(40, device=device).expand(64, -1)
    back[order, 40:55] = (
        torch.arange(40, 520, device=device).view(32, 15).repeat_interleave(2, 0)
    )
    back[order, 55:] = torch.arange(520, 1096, device=device).view(64, 9)
    if rotated:
        # Use a second packing for the permutation test.
        unique = unique.flip(0)
        back = len(unique) - 1 - back
    return unique, back.flatten()


class Fold(torch.nn.Module):
    def __init__(self, grid, audit=False):
        super().__init__()
        self.grid = grid
        self.calls = 0
        self.audit = audit
        self.reference = 0
        self.fallback = 0

    def forward(self, x, idx, w):
        check(len(x) == 4096 and idx.shape == w.shape == (4096, 8), "grid")
        args = x, idx, w
        unique, back = plan(x.device, bool(self.calls))
        self.calls += 1
        compact = tuple(v.index_select(0, unique) for v in args)
        if not all(
            v.equal(b.index_select(0, back)) for v, b in zip(args, compact, strict=True)
        ):
            self.fallback += 1
            return self.grid(*args)
        chunks = [torch.cat((v, v[:56])).view(18, 64, -1) for v in compact]
        joined = torch.cat(
            [tally.fixed(self.grid.ex, *(v[j] for v in chunks)) for j in range(18)]
        )
        result = joined.index_select(0, back)
        if self.audit:
            check(self.grid(*args).equal(result), "whole reference grid")
            self.reference += 64
        else:
            i = (self.calls * 19) % 64
            sl = slice(i * 64, i * 64 + 64)
            check(
                tally.fixed(self.grid.ex, *(v[sl].contiguous() for v in args)).equal(
                    result[sl]
                ),
                "position reference grid",
            )
            self.reference += 1
        return result


def step(g, layer, lm, head, i, t, counters):
    grid = layer.mlp.experts
    # Verify one whole pair of batches at every layer, rotating which prompts carry the audit.
    k = counters[i][0] // 2
    fold = Fold(grid, audit=k == i % 16)
    layer.mlp.experts = fold
    try:
        g.port.step(layer, lm, head, i, t)
        check(fold.calls == 2, "native and permuted")
        counters[i][0] += fold.calls
        counters[i][1] += fold.reference
        counters[i][2] += fold.fallback
    finally:
        layer.mlp.experts = grid
