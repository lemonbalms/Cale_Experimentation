"""FP32 control reconstruction of gated delta updates with distinct read/write keys."""

import torch

from experiments.cale.causal_stats import check


def unit(x):
    x = x.float()
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1.0e-6)


def replay(q, read, write, v, g, beta):
    """Each query/key has one head, shared by both value heads. No cached prefix."""
    n, t, d = q.shape
    check(
        read.shape == write.shape == q.shape
        and g.shape == beta.shape == v.shape[:3]
        and v.shape[:2] == (n, t),
        "unaligned recurrence",
    )
    q, read, write = unit(q) / (d**0.5), unit(read), unit(write)
    v, g, beta = v.float(), g.float().exp(), beta.float()
    state = torch.zeros(
        (n, v.shape[2], d, v.shape[3]), dtype=torch.float32, device=q.device
    )
    outputs = []
    for i in range(t):
        state = state * g[:, i, :, None, None]
        estimate = (state * read[:, i, None, :, None]).sum(-2)
        change = beta[:, i, :, None] * (v[:, i] - estimate)
        state = state + write[:, i, None, :, None] * change[:, :, None, :]
        outputs.append((state * q[:, i, None, :, None]).sum(-2))
    return torch.stack(outputs, dim=1)


def combinations(q, k, alternate, v, g, beta):
    """Rows of the two-factor experiment, evaluated in one joint batch."""
    rep = lambda x: torch.cat([x] * 4)
    reads = torch.cat([k, alternate, k, alternate])
    writes = torch.cat([k, k, alternate, alternate])
    y = replay(rep(q), reads, writes, rep(v), rep(g), rep(beta))
    return dict(
        zip(("original", "estimate", "direction", "changed"), y.chunk(4), strict=True)
    )
